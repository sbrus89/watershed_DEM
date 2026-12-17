#!/usr/bin/env python
"""Export a region product as buffered NetCDF tiles (+ overview plots).

One CF-1.8 NetCDF per product tile: the 0.25-deg tile plus `overlap_km` of
data from the neighbouring tiles on every side, shifted by one constant
vertical offset (NAVD88 -> MSL). Reads the product only. Steps (idempotent;
`all` runs both):
  tiles   write <root>/tiles/<prefix>_N..._W....nc for every tile (or --tile)
  plot    3x3 overview PNG next to each NetCDF (like plot_cudem_tile.py)

See dem_pipeline/nc_export.py and docs/ARCHITECTURE.md §13.

  python scripts/export_netcdf.py all --nproc 4
  python scripts/export_netcdf.py tiles --tile n40x00_w075x25 --overlap-km 10
"""

import argparse
import logging
import multiprocessing as mp

import dem_pipeline as dp
from dem_pipeline import nc_export

log = logging.getLogger("export_netcdf")
_STATE = {}


def _init(cfg_path, overlap_km):
    dp.setup_logging()
    e = nc_export.load_export_config(cfg_path)
    if overlap_km is not None:
        e["netcdf"]["overlap_km"] = overlap_km
    _STATE["e"] = e


def _tile(args):
    tile, force = args
    try:
        st = nc_export.export_tile(_STATE["e"], tile, force=force)
        return tile, st, None
    except Exception as exc:  # report and keep going; exit status reflects it
        logging.getLogger("export_netcdf").exception("%s failed", tile)
        return tile, None, repr(exc)


def _plot(args):
    tile, force = args
    from dem_pipeline import nc_plot
    e = _STATE["e"]
    nc = nc_export.nc_path(e, tile)
    png = nc.with_suffix(".png")
    try:
        if not nc.exists():
            return tile, None, "no NetCDF (run 'tiles' first)"
        if not force and png.exists() and png.stat().st_mtime >= nc.stat().st_mtime:
            return tile, {"mode": "skip"}, None
        import xarray as xr
        with xr.open_dataset(nc, engine="netcdf4") as ds:
            contrib = ds.attrs.get("contributing_tiles", "")
        tifs = [nc_export.product_tile(e, t) for t in contrib.split(",") if t]
        nc_plot.plot_tile(nc, tifs, png, label=e["_product"]["name"],
                          dpi=int(e.get("plot", {}).get("dpi", 150)),
                          downsample=int(e.get("plot", {}).get("downsample", 8)))
        return tile, {"mode": "write"}, None
    except Exception as exc:
        logging.getLogger("export_netcdf").exception("%s plot failed", tile)
        return tile, None, repr(exc)


def run(step, cfg_path, only, nproc, force, overlap_km):
    _init(cfg_path, overlap_km)
    tiles = list(_STATE["e"]["_product"]["tiles"])
    if only:
        unknown = set(only) - set(tiles)
        if unknown:
            raise SystemExit(f"not in the product: {sorted(unknown)}")
        tiles = [t for t in tiles if t in only]
    fn = _tile if step == "tiles" else _plot
    work = [(t, force) for t in tiles]
    if nproc <= 1:
        results = map(fn, work)
    else:
        pool = mp.get_context("fork").Pool(nproc, initializer=_init,
                                           initargs=(cfg_path, overlap_km),
                                           maxtasksperchild=16)
        results = pool.imap_unordered(fn, work)
    failed = []
    for i, (tile, st, err) in enumerate(results, 1):
        if err:
            failed.append(tile)
            log.info("[%d/%d] %s %s FAILED %s", i, len(tiles), step, tile, err)
        else:
            extra = ""
            if st.get("mode") == "write" and "shape" in st:
                extra = (f" {st['shape'][1]}x{st['shape'][0]} px, valid {st['valid_frac']:.1%}"
                         f" (native {st['native_valid_frac']:.1%}), {len(st['contributors'])} tiles"
                         + (f", bilinear {st['bilinear']}" if st["bilinear"] else ""))
            log.info("[%d/%d] %s %s %s%s", i, len(tiles), step, tile, st["mode"], extra)
    if nproc > 1:
        pool.terminate()       # all results in hand (see burn_region.py)
        pool.join()
    if failed:
        raise SystemExit(f"{len(failed)} tile(s) failed: {failed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(dp.path("config", "netcdf_region02.yaml")))
    ap.add_argument("step", choices=["tiles", "plot", "all"])
    ap.add_argument("--tile", action="append", help="restrict to these tiles (repeatable)")
    ap.add_argument("--overlap-km", type=float, default=None,
                    help="override netcdf.overlap_km from the config")
    ap.add_argument("--nproc", type=int, default=2,
                    help="worker processes (~2 GB each at a 5 km buffer)")
    ap.add_argument("--force", action="store_true", help="rewrite even if up to date")
    args = ap.parse_args()
    dp.setup_logging()
    for step in (["tiles", "plot"] if args.step == "all" else [args.step]):
        run(step, args.config, args.tile, args.nproc, args.force, args.overlap_km)


if __name__ == "__main__":
    main()
