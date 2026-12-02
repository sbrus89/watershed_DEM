#!/usr/bin/env python
"""Stage 03: discover all source downloads and write manifests/downloads.csv.

- S1M tiles via the TNM API (polygon query with bbox fallback).
- Gap detection: buffered basin minus S1M footprints -> query project-based
  1-m DEM for the gaps; anything still uncovered gets 1/3" 1-degree tiles.
- NHDPlus HR GDB (water mask) and EAARL-B (ScienceBase via DOI, including
  the lidar-void polygons).
- eHydro CENAP survey ZIPs from the AGOL FeatureServer (all surveys kept in
  the manifest; newest-per-footprint selection happens in stage 06).
"""

import argparse
import logging
import re
from pathlib import Path

import dem_pipeline as dp
from dem_pipeline.download import write_manifest
from dem_pipeline.tnm import query_products, simplify_polygon_for_api

log = logging.getLogger("03_discover_tiles")


def discover_tnm(dataset: str, basin_geom, cfg, dest_dir) -> list[dict]:
    """Query TNM for a dataset, post-filter to the basin, build rows."""
    from shapely.geometry import box

    poly = simplify_polygon_for_api(basin_geom)
    items = query_products(
        dataset,
        bbox=tuple(cfg["project"]["bbox"]) if poly is None else None,
        polygon_wkt=poly,
    )
    rows, seen = [], set()
    for it in items:
        url = it.get("downloadURL") or ""
        if not url.lower().endswith(".tif") or url in seen:
            continue
        bb = it.get("boundingBox") or {}
        if bb:
            fp = box(bb["minX"], bb["minY"], bb["maxX"], bb["maxY"])
            if not basin_geom.intersects(fp):
                continue
        seen.add(url)
        rows.append({
            "url": url,
            "dest": str(dest_dir / url.rsplit("/", 1)[1]),
            "size": it.get("sizeInBytes") or "",
            "source": dest_dir.name,
            "tile": "",
            "bbox": (f"{bb['minX']} {bb['minY']} {bb['maxX']} {bb['maxY']}"
                     if bb else ""),
            "_bbox": bb,
        })
    return rows


def footprint_union(rows):
    from shapely.geometry import box
    from shapely.ops import unary_union

    boxes = [box(r["_bbox"]["minX"], r["_bbox"]["minY"],
                 r["_bbox"]["maxX"], r["_bbox"]["maxY"])
             for r in rows if r.get("_bbox")]
    return unary_union(boxes) if boxes else None


def dem13_rows(gap_geom, cfg) -> list[dict]:
    """1-degree 1/3-arc-second tiles covering any residual gap polygons.

    dem13 is the last-resort land fallback (priority 3, below S1M and the
    project 1-m DEMs): a residual gap is just as likely to be open water
    (no 1/3" land tile exists there at all) as it is a real coverage hole,
    so a 404 here is an expected outcome, not a download failure. Candidates
    are restricted to cells that actually intersect the gap polygon (not
    just its bounding box) and confirmed to exist via HEAD before being
    queued, so stage 04 never has to fail a whole run over a cell that was
    never going to have data.
    """
    import math

    import requests
    from shapely.geometry import box

    dest = dp.path(cfg["sources"]["dem13"]["dir"])
    pattern = cfg["sources"]["dem13"]["url_pattern"]
    timeout = cfg["download"]["timeout_s"]
    w, s, e, n = gap_geom.bounds
    rows = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            if not gap_geom.intersects(box(lon, lat, lon + 1, lat + 1)):
                continue
            tile = f"n{lat + 1:02d}w{abs(lon):03d}"
            url = pattern.format(tile=tile)
            try:
                exists = requests.head(url, allow_redirects=True,
                                        timeout=timeout).status_code == 200
            except requests.RequestException:
                exists = False
            if not exists:
                log.warning("dem13 %s: no tile at %s -- treating gap cell as "
                            "water/no-land-coverage", tile, url)
                continue
            rows.append({"url": url, "dest": str(dest / url.rsplit("/", 1)[1]),
                         "size": "", "source": "dem13", "tile": tile,
                         "bbox": f"{lon} {lat} {lon + 1} {lat + 1}"})
    return rows


def _ehydro_district_where(district) -> str:
    """FeatureServer `where` clause for one district code or a list of them.

    A basin can straddle USACE district boundaries (HUC-4 0208 Lower
    Chesapeake: CENAO Norfolk *and* CENAB Baltimore surveys inside the
    polygon), so `sources.ehydro.district` may be a string or a list.
    Codes are validated rather than escaped: they are always 5 letters.
    """
    codes = [district] if isinstance(district, str) else list(district)
    if not codes:
        raise ValueError("sources.ehydro.district is empty")
    for c in codes:
        if not (isinstance(c, str) and c.isalpha() and c.isupper()):
            raise ValueError(f"implausible USACE district code: {c!r}")
    return "usacedistrictcode IN (" + ",".join(f"'{c}'" for c in codes) + ")"


def ehydro_rows(cfg, basin_geom) -> list[dict]:
    import requests

    scfg = cfg["sources"]["ehydro"]
    dest = dp.path(scfg["dir"])
    where = _ehydro_district_where(scfg["district"])
    rows, offset = [], 0
    while True:
        params = {
            "where": where,
            "outFields": "surveyjobidpk,sdsid,surveytype,channelareaidfk,"
                         "dateuploaded,surveydatestart,surveydateend,"
                         "sourcedatalocation",
            "returnGeometry": "true",
            "outSR": "4269",
            "f": "geojson",
            "resultOffset": offset,
            "resultRecordCount": 1000,
        }
        r = requests.get(scfg["feature_server"], params=params, timeout=120)
        r.raise_for_status()
        data = r.json()
        feats = data.get("features", [])
        if not feats:
            break
        from shapely.geometry import shape

        for f in feats:
            props = f["properties"]
            url = props.get("sourcedatalocation") or ""
            if not url:
                continue
            geom = shape(f["geometry"]) if f.get("geometry") else None
            if geom is not None and not basin_geom.intersects(geom):
                continue
            b = geom.bounds if geom is not None else None
            rows.append({
                "url": url,
                "dest": str(dest / url.rsplit("/", 1)[1]),
                "size": "",
                "source": "ehydro",
                "tile": str(props.get("surveydateend") or ""),
                "bbox": f"{b[0]} {b[1]} {b[2]} {b[3]}" if b else "",
            })
        offset += len(feats)
        if not data.get("properties", {}).get("exceededTransferLimit") and \
           len(feats) < 1000:
            break
    rows = _drop_test_duplicates(rows)
    log.info("eHydro: %d basin-intersecting surveys", len(rows))
    return rows


def _drop_test_duplicates(rows: list[dict]) -> list[dict]:
    """Drop `<survey>_TEST.ZIP` catalog records that shadow a real survey.

    The eHydro catalog listed CENAN_DIS_NY_22_FII_20260304_OT_5624_60_TEST.ZIP
    (0203, found 2026-11-16) next to the real ..._60.ZIP with an identical
    date and footprint; the _TEST blob is a 404, so stage 04 failed the whole
    run on a file that is not data. Only a _TEST record whose non-_TEST twin
    is also present is dropped: a lone _TEST record is kept, so if it is a
    real survey that was merely named oddly it is still fetched (and a 404
    still fails loudly rather than silently losing coverage).
    """
    def stem(r):
        return Path(r["dest"]).stem
    stems = {stem(r).upper() for r in rows}
    keep = []
    for r in rows:
        s = stem(r).upper()
        if s.endswith("_TEST") and s[:-len("_TEST")] in stems:
            log.warning("eHydro: dropping catalog test record %s (real "
                        "survey %s is also listed)", Path(r["dest"]).name,
                        stem(r)[:-len("_TEST")])
            continue
        keep.append(r)
    return keep


def coned_rows(cfg, basin_geom) -> list[dict]:
    """Basin-intersecting CoNED tiles, via NOAA's published tile-index shapefile.

    Unlike cudem19 (whose ncei19_* filenames encode their own lat/lon corner,
    see select_cudem_urls in stage 02), CoNED filenames are opaque row/col
    codes (NJ_DE_Topobathy_DEM_v2_{row}_{col}.tif) with no geographic meaning
    -- the only way to know which tiles the basin actually needs is the
    per-tile footprint polygon NOAA publishes alongside the collection. The
    plain urllist has no bbox at all, so downloading it as before would
    unconditionally queue the entire ~95 GB NJ/DE collection (1560 files)
    regardless of --tile, since fetch_manifest's bounds filter passes any row
    without a bbox through unfiltered.
    """
    import zipfile

    from dem_pipeline.download import fetch

    scfg = cfg["sources"]["coned"]
    dest = dp.path(scfg["dir"])
    cache_dir = dp.path("manifests", "cache")
    zip_path = fetch(scfg["tileindex_zip"], cache_dir / "coned_tileindex.zip")
    extract_dir = cache_dir / "coned_tileindex"
    if not extract_dir.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
    shp = next(extract_dir.glob("*.shp"))

    import geopandas as gpd

    idx = gpd.read_file(shp)
    if idx.crs is not None and idx.crs.to_epsg() != 4269:
        idx = idx.to_crs(4269)
    hits = idx[idx.intersects(basin_geom)]

    # NOAA's tileindex is not fully backed by real S3 objects -- confirmed
    # 2026-09-09 (see the coned-covers-offshore-gap memory) that some listed
    # tiles 404. fetch_manifest raises once ALL rows finish if any failed, so
    # a queued phantom tile would fail the whole basin download after every
    # real file already succeeded. Probe existence up front instead, same
    # rationale as dem13_rows' HEAD check above.
    import requests

    timeout = cfg["download"]["timeout_s"]
    candidates = list(hits.iterrows())

    def exists(row):
        url = row[1]["url"]
        try:
            return url, requests.head(url, allow_redirects=True,
                                       timeout=timeout).status_code == 200
        except requests.RequestException:
            return url, False

    from concurrent.futures import ThreadPoolExecutor

    live = {}
    with ThreadPoolExecutor(max_workers=16) as ex:
        for url, ok in ex.map(exists, candidates):
            live[url] = ok

    rows = []
    n_missing = 0
    for _, r in hits.iterrows():
        url = r["url"]
        if not live[url]:
            n_missing += 1
            continue
        w, s, e, n = r.geometry.bounds
        rows.append({"url": url, "dest": str(dest / url.rsplit("/", 1)[1]),
                     "size": "", "source": "coned", "tile": "",
                     "bbox": f"{w} {s} {e} {n}"})
    log.info("CoNED: %d of %d basin-intersecting tiles exist on S3 (%d "
             "listed in the tileindex but 404 -- treating as gaps)",
             len(rows), len(hits), n_missing)
    return rows


def nos_grids_rows(cfg) -> list[dict]:
    """Manifest rows for explicitly listed NAVD88 survey rasters.

    Each `sources.nos_grids.items` entry gives a download URL and its
    lon/lat bbox; the bbox lets stage 04/05 --tile filtering skip the
    multi-GB archives a single-tile test slice does not touch.
    """
    scfg = cfg["sources"].get("nos_grids")
    if not scfg or not scfg.get("enabled", True):
        return []
    dest = dp.path(scfg["dir"])
    pw, ps, pe, pn = cfg["project"]["bbox"]
    rows = []
    for it in scfg["items"]:
        w, s, e, n = it["bbox"]
        # must be a real box inside the project's coarse bbox: a [S, W, N, E]
        # slip still has w<e and s<n but lands nowhere near the basin, and
        # would silently drop the survey from every tile
        if not (w < e and s < n and w < pe and e > pw and s < pn and n > ps):
            raise ValueError(f"nos_grids item {it['url']}: bbox {it['bbox']} "
                             f"is not [W, S, E, N] inside project bbox "
                             f"{cfg['project']['bbox']}")
        rows.append({"url": it["url"],
                     "dest": str(dest / it["url"].rsplit("/", 1)[1]),
                     "size": "", "source": "nos_grids",
                     "tile": it.get("name", ""),
                     "bbox": f"{w} {s} {e} {n}"})
    log.info("nos_grids: %d survey rasters", len(rows))
    return rows


def cudem13_rows(cfg, tile_names=None, urllist_text=None) -> list[dict]:
    """NCEI CUDEM 1/3" tiles touching this basin's output tiles.

    Selected against the OUTPUT TILE set (stage 02's tiles_<huc4>.geojson),
    not the basin polygon: the pixels this source exists for are the open
    ocean inside coastal output tiles, which lies outside the HU4 polygon
    by definition. Each tile's nominal extent is padded by `pad_deg` so the
    compositor's padded working window (feather/fill radius past the tile
    edge) sees the same data on both sides of a seam. ncei13_* names use the
    same quarter-degree lattice as the output tiles.
    """
    import json

    from dem_pipeline.grid import lattice_tiles, nominal_extent, parse_tile_name

    scfg = cfg["sources"].get("cudem13")
    if not scfg or not scfg.get("enabled", True):
        return []
    if tile_names is None:
        with open(dp.output_tiles_geojson(cfg)) as f:
            tile_names = [ft["properties"]["tile"]
                          for ft in json.load(f)["features"]]
    if urllist_text is None:
        import requests

        r = requests.get(scfg["urllist"], timeout=cfg["download"]["timeout_s"])
        r.raise_for_status()
        urllist_text = r.text
    pad = scfg.get("pad_deg", 0.01)
    wanted = set()
    for t in tile_names:
        w, s, e, n = nominal_extent(t)
        wanted.update(lattice_tiles((w - pad, s - pad, e + pad, n + pad)))
    prefixes = tuple(scfg.get("url_prefixes") or ("",))
    dest = dp.path(scfg["dir"])
    rows, seen = [], set()
    for line in urllist_text.splitlines():
        url = line.strip()
        m = re.search(r"ncei13_(n\d{2}x\d{2}_w\d{3}x\d{2})_\w+\.tif$", url)
        if not m or not url.startswith(prefixes) or m.group(1) not in wanted:
            continue
        name = m.group(1)
        if name in seen:            # same cell republished in two folders
            raise ValueError(f"cudem13: tile {name} listed twice in the url "
                             f"list -- pin url_prefixes to one region")
        seen.add(name)
        parse_tile_name(name)
        w, s_, e, n = nominal_extent(name)
        rows.append({"url": url, "dest": str(dest / url.rsplit("/", 1)[1]),
                     "size": "", "source": "cudem13", "tile": name,
                     "bbox": f"{w} {s_} {e} {n}"})
    log.info("cudem13: %d tiles touch the %d output tiles", len(rows),
             len(tile_names))
    return rows


def nhdplushr_rows(cfg) -> list[dict]:
    """The basin's own NHDPlus HR GDB zip plus any neighbour HU4 zips.

    Neighbours go under nhdplushr/neighbors/ so stage 07 can never mistake
    one for the basin's own GDB (see 07_build_water_mask.nhd_water_polys).
    """
    ncfg = cfg["nhdplushr"]
    raw = dp.path("data", "raw", "nhdplushr")
    rows = [{"url": ncfg["url"], "dest": str(raw / ncfg["url"].rsplit("/", 1)[1]),
             "size": "", "source": "nhdplushr", "tile": ""}]
    for url in ncfg.get("neighbor_urls") or []:
        if url == ncfg["url"]:
            raise ValueError(f"nhdplushr.neighbor_urls lists the basin's own "
                             f"GDB {url}")
        rows.append({"url": url,
                     "dest": str(raw / "neighbors" / url.rsplit("/", 1)[1]),
                     "size": "", "source": "nhdplushr", "tile": ""})
    return rows


def _resolve_doi_to_item(doi: str) -> str | None:
    """ScienceBase item id behind a DOI, via the doi.org redirect."""
    import requests

    try:
        r = requests.head(f"https://doi.org/{doi}", allow_redirects=True,
                          timeout=120)
        m = re.search(r"/catalog/item/([0-9a-f]{24})", r.url)
        return m.group(1) if m else None
    except requests.RequestException as e:
        log.warning("DOI resolution failed for %s: %s", doi, e)
        return None


# EAARL-B data tiles are named for the NW corner of a 10 km UTM 18N block,
# e.g. Topobathy_e510000_n4560000_v1.zip -> [510000, 4550000, 520000, 4560000].
# Verified against the extracted raster: its bounds sit a metre outside the
# nominal corner, hence the pad below.
EAARLB_TILE_RE = re.compile(r"_e(\d{6,7})_n(\d{6,7})_", re.I)
EAARLB_TILE_M = 10000.0
EAARLB_PAD_M = 1000.0


def _eaarlb_tile_bbox(fname: str):
    """Nominal lon/lat bbox of an EAARL-B tile, or None if not a data tile."""
    m = EAARLB_TILE_RE.search(fname)
    if not m:
        return None
    from pyproj import Transformer

    e, n = float(m.group(1)), float(m.group(2))
    tr = Transformer.from_crs("EPSG:26918", "EPSG:4269", always_xy=True)
    xs = [e - EAARLB_PAD_M, e + EAARLB_TILE_M + EAARLB_PAD_M]
    ys = [n - EAARLB_TILE_M - EAARLB_PAD_M, n + EAARLB_PAD_M]
    lons, lats = tr.transform([xs[0], xs[1], xs[0], xs[1]],
                              [ys[0], ys[0], ys[1], ys[1]])
    return min(lons), min(lats), max(lons), max(lats)


def eaarlb_rows(cfg, basin_geom=None) -> list[dict]:
    """Resolve the EAARL-B release on ScienceBase and list its files.

    Data tiles are filtered to the basin: the release covers the whole
    Delaware from Hancock down, so an estuary-only clip_bbox would otherwise
    pull the entire upper-river survey (0.6 GB) that no output tile can read.
    Non-tile members (the FGDC xml, the 10 km grid index, and the lidar-void
    polygons) are small and always kept.
    """
    import requests
    from shapely.geometry import box

    scfg = cfg["sources"]["eaarlb"]
    dest = dp.path(scfg["dir"])
    doi = scfg["doi"]
    rows: list[dict] = []

    # A pinned item id wins; otherwise resolve the DOI. Do NOT go back to
    # ?filter=doi= -- ScienceBase ignores unrecognized filters silently and
    # answers with the entire catalog, so the failure looks like "found
    # nothing" rather than an error.
    root = scfg.get("sciencebase_item") or _resolve_doi_to_item(doi)
    if not root:
        log.warning("could not resolve DOI %s to a ScienceBase item", doi)
        return rows
    # walk the item tree: some releases are parent + child items, this one
    # carries all 24 data files directly on the parent.
    queue = [root]
    seen_items = set()
    n_skipped = [0]
    while queue:
        item_id = queue.pop()
        if item_id in seen_items:
            continue
        seen_items.add(item_id)
        ir = requests.get(
            f"https://www.sciencebase.gov/catalog/item/{item_id}",
            params={"format": "json", "fields": "title,files"},
            timeout=120,
        )
        ir.raise_for_status()
        for f in ir.json().get("files", []) or []:
            fname = f.get("name", "")
            if not fname.lower().endswith((".tif", ".zip", ".shp", ".xml")):
                continue
            bb = _eaarlb_tile_bbox(fname)
            if bb is not None and basin_geom is not None:
                if not basin_geom.intersects(box(*bb)):
                    n_skipped[0] += 1
                    continue
            rows.append({"url": f["url"], "dest": str(dest / fname),
                         "size": f.get("size") or "", "source": "eaarlb",
                         "tile": ""})
        cr = requests.get(
            "https://www.sciencebase.gov/catalog/items",
            params={"parentId": item_id, "format": "json", "fields": "id",
                    "max": 1000},
            timeout=120,
        )
        if cr.ok:
            queue.extend(it["id"] for it in cr.json().get("items", []))
    log.info("EAARL-B: %d files discovered via ScienceBase (%d tiles outside "
             "the basin skipped)", len(rows), n_skipped[0])
    if not rows:
        log.warning("EAARL-B discovery returned nothing -- resolve DOI %s "
                    "manually and add rows to manifests/downloads.csv", doi)
    return rows


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    dp.setup_logging()
    cfg = dp.load_config()

    import geopandas as gpd

    boundary = gpd.read_file(dp.huc4_boundary_gpkg(cfg), layer="huc4_buffered")
    basin_geom = boundary.geometry.union_all()

    rows: list[dict] = []

    # --- land stack -------------------------------------------------------
    s1m = discover_tnm(cfg["sources"]["s1m"]["tnm_dataset"], basin_geom, cfg,
                       dp.path(cfg["sources"]["s1m"]["dir"]))
    log.info("S1M: %d tiles", len(s1m))
    rows += s1m

    covered = footprint_union(s1m)
    gaps = basin_geom.difference(covered.buffer(0)) if covered else basin_geom
    if not gaps.is_empty and gaps.area > 1e-6:
        log.info("S1M gap area: %.4f deg^2 -- querying project 1-m DEMs",
                 gaps.area)
        proj = discover_tnm(cfg["sources"]["dem1m_projects"]["tnm_dataset"],
                            gaps, cfg,
                            dp.path(cfg["sources"]["dem1m_projects"]["dir"]))
        log.info("project 1-m: %d tiles for gaps", len(proj))
        rows += proj
        covered2 = footprint_union(proj)
        residual = gaps.difference(covered2.buffer(0)) if covered2 else gaps
        if not residual.is_empty and residual.area > 1e-6:
            log.warning("residual 1-m gap area %.4f deg^2 -> 1/3\" fallback",
                        residual.area)
            rows += dem13_rows(residual, cfg)

    # --- water stack + masks ---------------------------------------------
    rows += ehydro_rows(cfg, basin_geom)
    rows += eaarlb_rows(cfg, basin_geom)
    rows += nos_grids_rows(cfg)
    rows += cudem13_rows(cfg)
    rows += nhdplushr_rows(cfg)
    if cfg["sources"]["coned"].get("enabled"):
        rows += coned_rows(cfg, basin_geom)

    for r_ in rows:
        r_.pop("_bbox", None)
    out = dp.path("manifests", "downloads.csv")
    write_manifest(rows, out)
    by_source: dict[str, int] = {}
    for r_ in rows:
        by_source[r_["source"]] = by_source.get(r_["source"], 0) + 1
    log.info("wrote %s: %d files %s", out, len(rows), by_source)


if __name__ == "__main__":
    main()
