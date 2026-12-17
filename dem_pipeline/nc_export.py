"""Buffered NetCDF export of a finished region product (merged or burned).

One CF-1.8 NetCDF file per 0.25-degree product tile, covering the tile plus an
adjustable overlap buffer (km) filled from the neighbouring tiles, so that
mesh cells straddling a tile edge still see DEM data when the subgrid
pre-processing reads one file at a time. Layout, attributes, buffer rule and
the overview plot follow /global/cfs/cdirs/m4457/CUDEM_download
(download_cudem.py / plot_cudem_tile.py); the CUDEM download and VDatum REST
steps are replaced by reading the product's own tiles and adding ONE constant
vertical offset (NAVD88 -> open-coast MSL; ARCHITECTURE.md section 13).

Differences from the CUDEM script, both deliberate:
- the buffered extent is snapped outward onto the centre tile's own pixel
  lattice and every on-lattice pixel is copied, not resampled (rasterio.merge
  with explicit bounds re-grids onto the bbox edge, shifting up to 1/2 px);
- a neighbour registered off that lattice (region 02: the half-pixel CUDEM
  tile n37x00_w076x00) is bilinearly resampled, never nearest-shifted.

Driver: scripts/export_netcdf.py; config: config/netcdf_region02.yaml.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import yaml

from . import path as repo_path
from .grid import TILE_DEG, lattice_tiles, nominal_extent

log = logging.getLogger(__name__)

EXPORT_VERSION = 1           # bump when the written content changes meaning
FILL = np.float32(9.96921e36)    # NetCDF default float fill (as the CUDEM files)
ALIGN_TOL_PX = 0.01          # same tolerance as merge.restamp_tol_px / burn.Lattice


# ── config / product ──────────────────────────────────────────────────────────

def _resolve(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else repo_path(str(q))


def load_export_config(path: str | Path) -> dict:
    """Export config + the product it reads (`product_config`: a burn config,
    recognised by its `merge_config` key, or a merge config)."""
    with open(path) as f:
        e = yaml.safe_load(f)
    e["_path"] = str(Path(path).resolve())
    pc = _resolve(e["product_config"])
    with open(pc) as f:
        raw = yaml.safe_load(f)
    from . import merge
    if "merge_config" in raw:
        from . import burn
        b = burn.load_burn_config(pc)
        mcfg = b["_merge"]
        tiles_dir = burn.out_root(b) / "tiles"
        proj = b["project"]
    else:
        mcfg = merge.load_merge_config(pc)
        tiles_dir = merge.tiles_dir(mcfg)
        proj = mcfg["project"]
    paths = merge.prepared_paths(mcfg)
    if not paths["grid"].exists() or not paths["tiles"].exists():
        raise SystemExit(f"merged product not prepared: {paths['grid'].parent}")
    with open(paths["tiles"]) as f:
        tiles = sorted(ft["properties"]["tile"] for ft in json.load(f)["features"])
    e["_product"] = {"name": proj["name"], "version": proj["version"],
                     "tiles_dir": str(tiles_dir), "grid": str(paths["grid"]),
                     "tiles": tiles, "config": str(pc)}
    return e


def product_tile(e: dict, tile: str) -> Path:
    p = e["_product"]
    return Path(p["tiles_dir"]) / f"{p['name']}_{tile}_{p['version']}.tif"


def out_root(e: dict) -> Path:
    return Path(e["output"]["root"])


def nc_path(e: dict, tile: str) -> Path:
    return out_root(e) / "tiles" / nc_filename(e["netcdf"]["file_prefix"], tile)


def stats_path(e: dict, tile: str) -> Path:
    return out_root(e) / "manifests" / "netcdf_stats" / f"{tile}.json"


# ── buffer geometry (identical rule to download_cudem.py) ────────────────────

def km_to_deg(km: float, lat: float) -> tuple[float, float]:
    """(delta_lat_deg, delta_lon_deg) equivalent to `km` at `lat`."""
    return km / 111.0, km / (111.0 * math.cos(math.radians(lat)))


def buffered_bbox(tile: str, overlap_km: float) -> tuple[float, float, float, float]:
    """(west, south, east, north): nominal 0.25-deg tile + overlap on all sides,
    degrees per km taken at the tile's centre latitude."""
    w, s, e, n = nominal_extent(tile)
    dlat, dlon = km_to_deg(overlap_km, s + TILE_DEG / 2.0)
    return w - dlon, s - dlat, e + dlon, n + dlat


def sw_corner(tile: str) -> tuple[float, float]:
    w, s, _, _ = nominal_extent(tile)
    return w, s


def nc_filename(prefix: str, tile: str) -> str:
    """CUDEM-script naming by SW corner: <prefix>_N39.75_W075.25.nc."""
    lon, lat = sw_corner(tile)
    lat_tag = f"{'S' if lat < 0 else 'N'}{abs(lat):05.2f}"
    lon_tag = f"{'W' if lon < 0 else 'E'}{abs(lon):06.2f}"
    return f"{prefix}_{lat_tag}_{lon_tag}.nc"


def target_grid(center_gt, bbox) -> tuple[tuple[float, ...], int, int]:
    """Geotransform/size of the bbox snapped OUTWARD onto the centre tile's
    pixel lattice (the result's pixel edges are the centre tile's)."""
    g0, rx, _, g3, _, ry = center_gt
    ry = -ry
    w, s, e, n = bbox
    eps = 1e-6                    # don't add a pixel for float noise on an edge
    j0 = math.floor((w - g0) / rx + eps)
    j1 = math.ceil((e - g0) / rx - eps)
    i0 = math.floor((g3 - n) / ry + eps)
    i1 = math.ceil((g3 - s) / ry - eps)
    gt = (g0 + j0 * rx, rx, 0.0, g3 - i0 * ry, 0.0, -ry)
    return gt, j1 - j0, i1 - i0


def _lattice_offset(src_gt, dst_gt) -> tuple[float, float, bool]:
    """(row, col) of the source origin in destination pixels, and whether it
    is on the destination lattice (integer offset, negligible size drift)."""
    c = (src_gt[0] - dst_gt[0]) / dst_gt[1]
    r = (dst_gt[3] - src_gt[3]) / -dst_gt[5]
    on = abs(c - round(c)) <= ALIGN_TOL_PX and abs(r - round(r)) <= ALIGN_TOL_PX
    return r, c, on


# ── assembly ──────────────────────────────────────────────────────────────────

def _read_f4(path: Path):
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1).astype("f4")
        nd = src.nodata
        gt = src.transform.to_gdal()
        crs = src.crs
    if nd is not None:
        a[a == nd] = np.nan
    a[~np.isfinite(a)] = np.nan
    return a, gt, crs


def assemble_buffer(tile: str, tiles: list[str], tile_path, overlap_km: float) -> dict:
    """Buffered elevation for `tile` on its own lattice, N->S rows, NaN = no data.

    The centre tile is written first and wins everywhere it has data
    (including its collar); neighbours only fill pixels still empty, in
    sorted-name order. `tile_path(name)` -> GeoTIFF path. Values are copied
    for on-lattice tiles, bilinear-resampled for off-lattice ones.
    Returns z (N->S), gt, crs, contributors (tiles that supplied pixels),
    bilinear (off-lattice tiles that did), bbox.
    """
    from rasterio.warp import Resampling, reproject

    z_c, gt_c, crs = _read_f4(tile_path(tile))
    bbox = buffered_bbox(tile, overlap_km)
    gt, w, h = target_grid(gt_c, bbox)
    z = np.full((h, w), np.nan, "f4")
    tile_set = set(tiles)
    order = [tile] + sorted(t for t in lattice_tiles(bbox) if t in tile_set and t != tile)
    used, bilinear = [], []
    for t in order:
        a, sgt, scrs = (z_c, gt_c, crs) if t == tile else _read_f4(tile_path(t))
        r, c, on = _lattice_offset(sgt, gt)
        if on:
            r, c = round(r), round(c)
            r0, c0 = max(r, 0), max(c, 0)
            r1, c1 = min(r + a.shape[0], h), min(c + a.shape[1], w)
            if r1 <= r0 or c1 <= c0:
                continue
            src = a[r0 - r:r1 - r, c0 - c:c1 - c]
            dst = z[r0:r1, c0:c1]
            m = np.isnan(dst) & np.isfinite(src)
            dst[m] = src[m]
            n = int(m.sum())
        else:
            from rasterio.transform import Affine
            tmp = np.full((h, w), np.nan, "f4")
            reproject(a, tmp, src_transform=Affine.from_gdal(*sgt), src_crs=scrs,
                      src_nodata=np.nan, dst_transform=Affine.from_gdal(*gt),
                      dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
            m = np.isnan(z) & np.isfinite(tmp)
            z[m] = tmp[m]
            n = int(m.sum())
            if n:
                bilinear.append(t)
            log.info("%s: neighbour %s off the lattice (%+.3f/%+.3f px) -> bilinear, %d px",
                     tile, t, r - round(r), c - round(c), n)
        if n or t == tile:
            used.append(t)
    return {"z": z, "gt": gt, "crs": crs, "contributors": used, "bilinear": bilinear,
            "bbox": bbox}


def coords(gt, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre lon (W->E) and lat (S->N, ascending) for an N->S raster."""
    lons = gt[0] + (np.arange(w) + 0.5) * gt[1]
    lats = gt[3] + (np.arange(h) + 0.5) * gt[5]
    return lons, lats[::-1].copy()


# ── NetCDF ────────────────────────────────────────────────────────────────────

def write_netcdf(path: Path, data_sn: np.ndarray, lons, lats, *, var_attrs: dict,
                 global_attrs: dict, complevel: int) -> None:
    """CF-1.8 NetCDF4 like download_cudem.save_netcdf; atomic (.tmp + rename)."""
    import xarray as xr

    ds = xr.Dataset(
        {"elevation": xr.DataArray(data_sn.astype(np.float32), dims=["lat", "lon"],
                                   coords={"lat": lats, "lon": lons}, attrs=var_attrs)},
        attrs=global_attrs)
    ds["lat"].attrs = {"long_name": "latitude", "standard_name": "latitude",
                       "units": "degrees_north", "axis": "Y"}
    ds["lon"].attrs = {"long_name": "longitude", "standard_name": "longitude",
                       "units": "degrees_east", "axis": "X"}
    enc = {"_FillValue": FILL}
    if complevel > 0:
        ny, nx = data_sn.shape
        enc.update(zlib=True, complevel=int(complevel), shuffle=True,
                   chunksizes=(min(1024, ny), min(1024, nx)))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    ds.to_netcdf(tmp, format="NETCDF4", engine="netcdf4", encoding={"elevation": enc})
    tmp.rename(path)


def _file_sig(p: Path) -> list:
    st = p.stat()
    return [str(p), st.st_size, st.st_mtime_ns]


def fingerprint(e: dict, tile: str, contributors: list[str]) -> str:
    n = e["netcdf"]
    doc = {"export_version": EXPORT_VERSION,
           "overlap_km": float(n["overlap_km"]),
           "vertical_offset_m": float(n["vertical_offset_m"]),
           "vertical_datum": n["vertical_datum"],
           "complevel": int(n.get("complevel", 0)),
           "file_prefix": n["file_prefix"],
           "inputs": [_file_sig(product_tile(e, t)) for t in contributors]}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def _candidate_contributors(e: dict, tile: str) -> list[str]:
    tset = set(e["_product"]["tiles"])
    bbox = buffered_bbox(tile, float(e["netcdf"]["overlap_km"]))
    return [tile] + sorted(t for t in lattice_tiles(bbox) if t in tset and t != tile)


def export_tile(e: dict, tile: str, force: bool = False) -> dict:
    """Write one buffered NetCDF; skip when its fingerprint is unchanged.

    The fingerprint covers every product tile the buffer COULD read (not only
    those that contributed pixels), so a rewritten neighbour always triggers a
    re-export. Stats JSON is written last (resume marker).
    """
    n = e["netcdf"]
    out, sp = nc_path(e, tile), stats_path(e, tile)
    cands = _candidate_contributors(e, tile)
    fp = fingerprint(e, tile, cands)
    if not force and out.exists() and sp.exists():
        try:
            if json.loads(sp.read_text()).get("fingerprint") == fp:
                return {"tile": tile, "mode": "skip"}
        except (OSError, ValueError):
            pass

    overlap = float(n["overlap_km"])
    res = assemble_buffer(tile, cands, lambda t: product_tile(e, t), overlap)
    z = res["z"]
    off = float(n["vertical_offset_m"])
    z += np.float32(off)                       # NaN stays NaN
    h, w = z.shape
    lons, lats = coords(res["gt"], w, h)
    lon_sw, lat_sw = sw_corner(tile)
    p = e["_product"]
    var_attrs = {"long_name": "Topobathymetric elevation",
                 "standard_name": n.get("standard_name", "height_above_mean_sea_level"),
                 "units": "m", "vertical_datum": n["vertical_datum"]}
    gattrs = {
        "title": n.get("title", f"{p['name']} 1/9 arc-second topobathymetric DEM"),
        "source": (f"{p['name']}_{p['version']} region product ({p['config']}); "
                   f"tile {tile} + neighbours " + ",".join(res["contributors"])),
        "references": n.get("references", ""),
        "tile_sw_lon_deg": float(lon_sw), "tile_sw_lat_deg": float(lat_sw),
        "tile_size_deg": TILE_DEG, "overlap_km": overlap,
        "resolution_arcsec": "1/9",
        "vertical_datum": n["vertical_datum"],
        "vertical_offset_m": off,
        "vertical_offset_note": n.get("vertical_offset_note", ""),
        "horizontal_datum": n.get("horizontal_datum", "NAD83"),
        "product_tile": tile,
        "contributing_tiles": ",".join(res["contributors"]),
        "bilinear_resampled_tiles": ",".join(res["bilinear"]),
        "export_version": EXPORT_VERSION,
        "Conventions": "CF-1.8",
    }
    write_netcdf(out, z[::-1, :], lons, lats, var_attrs=var_attrs,
                 global_attrs=gattrs, complevel=int(n.get("complevel", 0)))

    # native-tile vs buffer validity, as the CUDEM script reports
    zs = z[::-1, :]
    ws, ss, es, ns = nominal_extent(tile)
    j0, j1 = np.searchsorted(lons, ws), np.searchsorted(lons, es, side="right")
    i0, i1 = np.searchsorted(lats, ss), np.searchsorted(lats, ns, side="right")
    nat = zs[i0:i1, j0:j1]
    fin = np.isfinite(zs)
    stats = {"tile": tile, "mode": "write", "fingerprint": fp, "file": str(out),
             "shape": [h, w], "contributors": res["contributors"],
             "bilinear": res["bilinear"], "candidates": cands,
             "native_valid_frac": float(np.isfinite(nat).mean()) if nat.size else 0.0,
             "valid_frac": float(fin.mean()),
             "z_min": float(np.nanmin(zs)) if fin.any() else None,
             "z_max": float(np.nanmax(zs)) if fin.any() else None,
             "bytes": out.stat().st_size}
    sp.parent.mkdir(parents=True, exist_ok=True)
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(stats, indent=1))
    tmp.rename(sp)
    return stats
