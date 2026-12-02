#!/usr/bin/env python
"""Stage 07: build water-mask vectors -> data/intermediate/water_mask/water_mask.gpkg.

Layers:
    water             NHDPlus HR water polygons (selected FTypes, dissolved),
                      plus neighbouring HU4s' estuary/sea-ocean polygons
                      (nhdplushr.neighbor_urls) inside the tile extent
    ehydro_footprint  survey hulls from stage 06
    eaarlb_footprint  EAARL-B raster tile footprints
    eaarlb_voids      lidar-void polygons shipped with the EAARL-B release

Rasterization onto each tile grid happens inside the compositor (stage 08);
this stage only prepares clean vectors.
"""

import argparse
import logging
import zipfile

import dem_pipeline as dp

log = logging.getLogger("07_build_water_mask")


def _extract_gdb(zpath):
    """The .gdb unpacked from `zpath`, extracting into a per-zip directory.

    Selected by the zip's own stem, never "the first .gdb under the dir":
    neighbour GDBs (below) share data/raw/nhdplushr/, so a bare rglob()[0]
    could silently build a basin's mask from the wrong HU4.
    """
    import pyogrio  # noqa: F401  (fail early if the GDB driver is missing)

    stem = zpath.name.removesuffix(".zip")
    for d in (zpath.parent, zpath.parent / stem):
        gdb = d / f"{stem}.gdb"
        if gdb.exists():
            return gdb
    extract = zpath.parent / stem
    with zipfile.ZipFile(zpath) as z:
        z.extractall(extract)
    gdbs = sorted(extract.rglob(f"{stem}.gdb")) or sorted(extract.rglob("*.gdb"))
    if not gdbs:
        raise SystemExit(f"no .gdb inside {zpath}")
    return gdbs[0]


def gdb_water(gdb, area_ftypes, wb_ftypes, min_waterbody_m2, bbox=None):
    """NHDArea/NHDWaterbody polygons of the given FTypes (EPSG:4269)."""
    import geopandas as gpd
    import pandas as pd
    import pyogrio

    layers = [l[0] for l in pyogrio.list_layers(gdb)]
    parts = []
    area_layer = next((l for l in layers if l.lower() == "nhdarea"), None)
    if area_layer and area_ftypes:
        area = gpd.read_file(gdb, layer=area_layer, bbox=bbox,
                             where=f"FType IN ({','.join(map(str, area_ftypes))})")
        parts.append(area[["geometry"]].to_crs(epsg=4269))
        log.info("%s NHDArea: %d polygons", gdb.stem, len(area))
    wb_layer = next((l for l in layers if l.lower() == "nhdwaterbody"), None)
    if wb_layer and wb_ftypes:
        wb = gpd.read_file(gdb, layer=wb_layer, bbox=bbox,
                           where=f"FType IN ({','.join(map(str, wb_ftypes))})")
        wb = wb.to_crs(epsg=26918)
        wb = wb[wb.area >= min_waterbody_m2].to_crs(epsg=4269)
        parts.append(wb[["geometry"]])
        log.info("%s NHDWaterbody (>= %g m^2): %d polygons",
                 gdb.stem, min_waterbody_m2, len(wb))
    if not parts:
        return None
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4269")


def tile_extent(cfg, pad_deg=0.01):
    """(w, s, e, n) of this basin's output tiles, padded past the compositor's
    working-window pad (fill_max_px = 50 px ~ 0.0015 deg)."""
    import json

    from dem_pipeline.grid import nominal_extent

    with open(dp.output_tiles_geojson(cfg)) as f:
        names = [ft["properties"]["tile"] for ft in json.load(f)["features"]]
    ext = [nominal_extent(n) for n in names]
    return (min(e[0] for e in ext) - pad_deg, min(e[1] for e in ext) - pad_deg,
            max(e[2] for e in ext) + pad_deg, max(e[3] for e in ext) + pad_deg)


def nhd_water_polys(cfg):
    """Own-HU4 water polygons U neighbouring HU4s' open tidal water.

    NHD assigns a water body to ONE HU4 GDB, which need not be the HU4 the
    WBD puts the pixels in: the Chesapeake Bay Estuary polygon over Tangier
    Sound / Fishing Bay ships only in the 0206 GDB although those waters are
    0208 territory. 0208's own mask was empty there, S1M's flat water surface
    won the land/water switch, and ~235 km2 of bay bathymetry (to -23 m) came
    out as a -0.66 m plate (adversarial review 2026-12-01). Neighbour GDBs
    contribute only the FTypes in `neighbor_*_ftypes` (estuary / sea-ocean by
    default): lakes and rivers across a basin line are hydroflattened in the
    lidar and do not have this failure mode.
    """
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import box

    ncfg = cfg["nhdplushr"]
    raw = dp.path("data", "raw", "nhdplushr")
    own = gdb_water(_extract_gdb(raw / ncfg["url"].rsplit("/", 1)[1]),
                    ncfg["nhdarea_ftypes"], ncfg["nhdwaterbody_ftypes"],
                    ncfg["min_waterbody_m2"])
    if own is None:
        raise SystemExit("no NHDArea/NHDWaterbody layers in the basin's own GDB")
    parts = [own]

    neighbours = ncfg.get("neighbor_urls") or []
    if neighbours:
        ext = tile_extent(cfg)
        for url in neighbours:
            zpath = raw / "neighbors" / url.rsplit("/", 1)[1]
            nb = gdb_water(_extract_gdb(zpath),
                           ncfg.get("neighbor_nhdarea_ftypes", [445]),
                           ncfg.get("neighbor_nhdwaterbody_ftypes", [493]),
                           ncfg["min_waterbody_m2"], bbox=ext)
            if nb is None or not len(nb):
                continue
            nb = gpd.clip(nb, box(*ext))
            nb = nb[~nb.geometry.is_empty]
            log.info("neighbour %s: %d tidal-water polygons in the tile extent",
                     zpath.stem, len(nb))
            parts.append(nb)

    merged = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True),
                              crs="EPSG:4269")
    return merged.dissolve().explode(index_parts=False).reset_index(drop=True)


def eaarlb_layers(cfg):
    """(tile footprints, void polygons) from the EAARL-B download dir."""
    import geopandas as gpd
    import rasterio
    from shapely.geometry import box

    raw = dp.path(cfg["sources"]["eaarlb"]["dir"])
    boxes = []
    for tif in sorted(raw.rglob("*.tif")):
        with rasterio.open(tif) as src:
            b = src.bounds
            crs = src.crs
        gdf = gpd.GeoDataFrame(geometry=[box(*b)], crs=crs).to_crs(epsg=4269)
        boxes.append(gdf.geometry.iloc[0])
    footprints = gpd.GeoDataFrame(geometry=boxes, crs="EPSG:4269")

    voids = None
    for shp in list(raw.rglob("*.shp")) + list(raw.rglob("*.gpkg")):
        if "void" in shp.stem.lower():
            voids = gpd.read_file(shp).to_crs(epsg=4269)
            break
    if voids is None:
        # void shapefiles may arrive zipped
        for z in raw.rglob("*.zip"):
            if "void" in z.stem.lower():
                extract = z.parent / z.stem
                if not extract.exists():
                    with zipfile.ZipFile(z) as zf:
                        zf.extractall(extract)
                shps = list(extract.rglob("*.shp"))
                if shps:
                    voids = gpd.read_file(shps[0]).to_crs(epsg=4269)
                    break
    return footprints, voids


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    dp.setup_logging()
    cfg = dp.load_config()

    import geopandas as gpd

    out = dp.path("data", "intermediate", "water_mask", "water_mask.gpkg")
    out.parent.mkdir(parents=True, exist_ok=True)

    water = nhd_water_polys(cfg)
    water.to_file(out, layer="water", driver="GPKG")
    log.info("water layer: %d polygons", len(water))

    fp_gpkg = dp.path("data", "intermediate", "ehydro_footprints.gpkg")
    if fp_gpkg.exists():
        gpd.read_file(fp_gpkg, layer="ehydro_footprint").to_file(
            out, layer="ehydro_footprint", driver="GPKG")

    footprints, voids = eaarlb_layers(cfg)
    if len(footprints):
        footprints.to_file(out, layer="eaarlb_footprint", driver="GPKG")
        log.info("eaarlb_footprint: %d tiles", len(footprints))
    if voids is not None and len(voids):
        voids.to_file(out, layer="eaarlb_voids", driver="GPKG")
        log.info("eaarlb_voids: %d polygons", len(voids))

    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
