"""Tests for the buffered NetCDF export (dem_pipeline.nc_export) on tiny tiles.

Synthetic product: 0.25-deg tiles of N=10 px (+1 px collar, like the 6 px of
real CUDEM-grid tiles), so a 6 km buffer at ~40 N is 3 px. Every pixel
carries its GLOBAL lattice index as its value, so any shift, flip or
resampling shows up as a wrong number, not a subtle difference.
"""

import json
import os

import numpy as np

from tests.util import importorskip, make_geotiff

N, COLLAR = 10, 1
RES = 0.25 / N
NODATA = -999999.0
X0, Y0 = -76.0, 41.0          # global index origin (west / north)
CENTRE = "n40x25_w075x50"     # lon [-75.50, -75.25], lat [40.00, 40.25]
RING = ["n40x50_w075x75", "n40x50_w075x50", "n40x50_w075x25",
        "n40x25_w075x75", "n40x25_w075x25",
        "n40x00_w075x75", "n40x00_w075x50", "n40x00_w075x25"]


def _index_value(lon, lat):
    """Global lattice index of the pixel whose centre is (lon, lat)."""
    J = np.floor((np.asarray(lon) - X0) / RES).astype("i8")
    I = np.floor((Y0 - np.asarray(lat)) / RES).astype("i8")
    return (I * 1000 + J).astype("f4")


def _write_tile(tiles_dir, tile, *, add=0.0, shift_px=0.0, ramp=False, hole=None):
    from rasterio.transform import Affine
    from dem_pipeline.grid import nominal_extent

    w, s, e, n = nominal_extent(tile)
    x0 = w - COLLAR * RES + shift_px * RES
    y0 = n + COLLAR * RES - shift_px * RES
    size = N + 2 * COLLAR
    lon = x0 + (np.arange(size) + 0.5) * RES
    lat = y0 - (np.arange(size) + 0.5) * RES
    LON, LAT = np.meshgrid(lon, lat)
    z = (LON * 1000.0).astype("f4") if ramp else _index_value(LON, LAT) + np.float32(add)
    if hole is not None:
        z[hole] = NODATA
    p = tiles_dir / f"prod_{tile}_v1.tif"
    make_geotiff(p, z, Affine(RES, 0, x0, 0, -RES, y0), "EPSG:4269", nodata=NODATA)
    return p


def _cfg(tmp_path, tiles, overlap_km=6.0, offset=0.12):
    return {"output": {"root": str(tmp_path / "out")},
            "netcdf": {"overlap_km": overlap_km, "file_prefix": "prod_9as",
                       "complevel": 1, "vertical_offset_m": offset,
                       "vertical_datum": "MSL = NAVD88 + 0.12 m"},
            "_product": {"name": "prod", "version": "v1", "config": "test",
                         "tiles_dir": str(tmp_path / "tiles"), "tiles": sorted(tiles)}}


def _product(tmp_path, **centre_kw):
    d = tmp_path / "tiles"
    _write_tile(d, CENTRE, **centre_kw)
    for t in RING:
        _write_tile(d, t)
    return [CENTRE] + RING


def _read(e, tile=CENTRE):
    import xarray as xr
    from dem_pipeline import nc_export
    with xr.open_dataset(nc_export.nc_path(e, tile), engine="netcdf4") as ds:
        return ds["lon"].values, ds["lat"].values, ds["elevation"].values, dict(ds.attrs)


def test_buffer_values_are_exact_copies_on_the_lattice(tmp_path):
    """Catches: re-gridding onto the bbox edge (the CUDEM script's
    rasterio.merge(bounds=...) -- up to 1/2 px shift), a N/S row flip, lat
    written descending, or the offset not applied. Every pixel, centre and
    buffer, must hold exactly its own lattice index + offset."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export

    e = _cfg(tmp_path, _product(tmp_path))
    st = nc_export.export_tile(e, CENTRE)
    lon, lat, z, attrs = _read(e)
    assert np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)
    LON, LAT = np.meshgrid(lon, lat)
    want = _index_value(LON, LAT) + np.float32(0.12)
    assert np.isfinite(z).all()
    assert np.array_equal(z, want)
    assert len(st["contributors"]) == 9 and st["bilinear"] == []
    assert attrs["vertical_offset_m"] == 0.12 and attrs["product_tile"] == CENTRE
    assert (attrs["tile_sw_lon_deg"], attrs["tile_sw_lat_deg"]) == (-75.5, 40.0)


def test_buffer_extent_covers_overlap_and_snaps_to_lattice(tmp_path):
    """Catches: a buffer computed in the wrong units / latitude (cells
    straddling the tile edge would again miss data), or snapping that cuts
    inside the requested overlap. Extent must cover nominal tile + overlap
    and exceed it by less than one pixel on each side."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export

    e = _cfg(tmp_path, _product(tmp_path), overlap_km=6.0)
    nc_export.export_tile(e, CENTRE)
    lon, lat, _, _ = _read(e)
    w, s, ea, n = nc_export.buffered_bbox(CENTRE, 6.0)
    dlat = 6.0 / 111.0
    assert abs((40.0 - s) - dlat) < 1e-12 and abs((n - 40.25) - dlat) < 1e-12
    edges = (lon[0] - RES / 2, lat[0] - RES / 2, lon[-1] + RES / 2, lat[-1] + RES / 2)
    assert edges[0] <= w + 1e-9 and edges[1] <= s + 1e-9
    assert edges[2] >= ea - 1e-9 and edges[3] >= n - 1e-9
    assert w - edges[0] < RES and s - edges[1] < RES
    assert edges[2] - ea < RES and edges[3] - n < RES


def test_centre_tile_wins_over_neighbour_collars(tmp_path):
    """Catches: neighbours written last (or blended) over the centre tile.
    Neighbours here read index + 0.5 everywhere; the centre's own raster,
    including its collar, must keep exact index values and only pixels
    beyond it take the neighbour value."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export
    from dem_pipeline.grid import nominal_extent

    d = tmp_path / "tiles"
    _write_tile(d, CENTRE)
    for t in RING:
        _write_tile(d, t, add=0.5)
    e = _cfg(tmp_path, [CENTRE] + RING, offset=0.0)
    nc_export.export_tile(e, CENTRE)
    lon, lat, z, _ = _read(e)
    LON, LAT = np.meshgrid(lon, lat)
    w, s, ea, n = nominal_extent(CENTRE)
    own = ((LON > w - COLLAR * RES) & (LON < ea + COLLAR * RES)
           & (LAT > s - COLLAR * RES) & (LAT < n + COLLAR * RES))
    idx = _index_value(LON, LAT)
    assert own.sum() == (N + 2 * COLLAR) ** 2
    assert np.array_equal(z[own], idx[own])
    assert np.array_equal(z[~own], idx[~own] + np.float32(0.5))


def test_nodata_and_missing_neighbours_stay_nan(tmp_path):
    """Catches: the offset added to the -999999 sentinel (a -999998.88 'depth'
    the subgrid code would trust), or a missing neighbour tile filled with
    anything but NaN/_FillValue."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export

    hole = (slice(4, 6), slice(4, 6))
    d = tmp_path / "tiles"
    _write_tile(d, CENTRE, hole=hole)
    present = [t for t in RING if t != "n40x25_w075x25"]      # east neighbour absent
    for t in present:
        _write_tile(d, t)
    e = _cfg(tmp_path, [CENTRE] + present)
    nc_export.export_tile(e, CENTRE)
    lon, lat, z, _ = _read(e)
    assert np.nanmin(z) > -1000
    assert np.isnan(z).sum() > 0
    LON, LAT = np.meshgrid(lon, lat)
    east = LON > -75.25 + COLLAR * RES
    mid = (LAT > 40.0 + COLLAR * RES) & (LAT < 40.25 - COLLAR * RES)   # off corner collars
    assert np.isnan(z[east & mid]).all()            # nothing there
    assert np.isfinite(z[~east & mid & (LON < -75.5)]).all()
    # the centre's 2x2 nodata hole (raster rows/cols 4-5 incl. collar offset)
    w0, n0 = -75.5 - COLLAR * RES, 40.25 + COLLAR * RES
    hole_px = ((LON > w0 + 4 * RES) & (LON < w0 + 6 * RES)
               & (LAT < n0 - 4 * RES) & (LAT > n0 - 6 * RES))
    assert hole_px.sum() == 4 and np.isnan(z[hole_px]).all()


def test_off_lattice_neighbour_is_bilinear_not_shifted(tmp_path):
    """Catches: copying a half-pixel-registered neighbour (region 02's
    n37x00_w076x00) with nearest / integer offsets -- a 1/2 px shift (12.5
    units on this ramp). A linear ramp is reproduced exactly by bilinear."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export

    d = tmp_path / "tiles"
    _write_tile(d, CENTRE)
    west = "n40x25_w075x75"
    _write_tile(d, west, ramp=True, shift_px=0.5)
    e = _cfg(tmp_path, [CENTRE, west], offset=0.0)
    st = nc_export.export_tile(e, CENTRE)
    assert st["bilinear"] == [west]
    lon, lat, z, attrs = _read(e)
    assert attrs["bilinear_resampled_tiles"] == west
    LON, LAT = np.meshgrid(lon, lat)
    sel = (LON < -75.5 - 1.5 * RES) & (LAT > 40.05) & (LAT < 40.2) & np.isfinite(z)
    assert sel.sum() > 0
    assert np.abs(z[sel] - LON[sel] * 1000.0).max() < 1e-2


def test_resume_skips_unchanged_and_reexports_on_input_change(tmp_path):
    """Catches: a resumed run trusting a stale NetCDF after a NEIGHBOUR tile
    was rewritten (e.g. a burn rerun) or after the overlap was changed --
    the buffer would silently carry old data."""
    importorskip("rasterio"); importorskip("netCDF4")
    from dem_pipeline import nc_export

    e = _cfg(tmp_path, _product(tmp_path))
    assert nc_export.export_tile(e, CENTRE)["mode"] == "write"
    assert nc_export.export_tile(e, CENTRE)["mode"] == "skip"
    p = _write_tile(tmp_path / "tiles", "n40x00_w075x50", add=3.0)
    st = os.stat(p)
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    assert nc_export.export_tile(e, CENTRE)["mode"] == "write"
    e["netcdf"]["overlap_km"] = 3.0
    assert nc_export.export_tile(e, CENTRE)["mode"] == "write"
    stats = json.loads(nc_export.stats_path(e, CENTRE).read_text())
    assert stats["mode"] == "write" and nc_export.nc_path(e, CENTRE).exists()


def test_filename_follows_cudem_script_sw_corner_convention():
    """Catches: naming by the NORTH edge (the tile-name convention) instead of
    the SW corner the CUDEM NetCDF files use -- every file would be off by
    one tile row for the subgrid reader."""
    from dem_pipeline.nc_export import nc_filename
    assert nc_filename("p", "n40x00_w075x25") == "p_N39.75_W075.25.nc"
    assert nc_filename("p", "n37x00_w076x00") == "p_N36.75_W076.00.nc"
