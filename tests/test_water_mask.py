"""Stage 07 water mask: neighbouring HU4 GDBs' tidal water.

Adversarial review 2026-12-01: the Chesapeake Bay Estuary polygon over
Tangier Sound / Fishing Bay ships only in the 0206 NHDPlus HR GDB although
WBD puts those waters in 0208. 0208's mask (own GDB only) was empty there,
S1M's flat water surface won, and ~235 km2 of bathymetry became a -0.66 m
plate.
"""

import importlib.util
import json
from pathlib import Path

from tests.util import importorskip

_SPEC = importlib.util.spec_from_file_location(
    "build_water_mask",
    Path(__file__).resolve().parents[1] / "scripts" / "07_build_water_mask.py",
)
wm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wm)

_NHD = "https://prd-tnm.example/NHDPLUS_H_{}_HU4_GDB.zip"
TILE = "n38x00_w076x00"          # w -76.00 s 37.75 e -75.75 n 38.00


def _gdb(path, area=(), waterbody=()):
    """A tiny NHDPlus-HR-shaped FileGDB. Items are (FType, shapely geom)."""
    import geopandas as gpd
    from shapely.geometry import box

    path.parent.mkdir(parents=True, exist_ok=True)
    for layer, items in (("NHDArea", area), ("NHDWaterbody", waterbody)):
        # FileGDB cannot write an empty/None geometry: an excluded FType far
        # away stands in for "no features" in an otherwise empty layer
        items = list(items) or [(0, box(-60.0, 10.0, -59.9, 10.1))]
        gpd.GeoDataFrame({"FType": [f for f, _ in items]},
                         geometry=[g for _, g in items], crs="EPSG:4269",
                         ).to_file(path, layer=layer, driver="OpenFileGDB")


def _setup(tmp_path, monkeypatch, neighbours=True):
    importorskip("geopandas")
    importorskip("pyogrio")
    from shapely.geometry import box

    raw = tmp_path / "data" / "raw" / "nhdplushr"
    # own 0208 GDB: one small lake in the tile, nothing over the sound
    _gdb(raw / "NHDPLUS_H_0208_HU4_GDB.gdb",
         waterbody=[(390, box(-75.80, 37.95, -75.79, 37.96))])
    # neighbour 0206: the estuary over the sound (in the tile, and spilling
    # far outside the tile extent), a lake, and a far-away estuary
    _gdb(raw / "neighbors" / "NHDPLUS_H_0206_HU4_GDB" / "NHDPLUS_H_0206_HU4_GDB.gdb",
         area=[(460, box(-75.85, 37.92, -75.84, 37.93))],              # river
         waterbody=[(493, box(-76.30, 37.80, -75.90, 37.90)),          # estuary
                    (390, box(-75.85, 37.85, -75.84, 37.86)),          # lake
                    (493, box(-77.50, 39.00, -77.40, 39.10))])         # far
    (tmp_path / "config").mkdir()
    tiles = tmp_path / "config" / "tiles_0208.geojson"
    tiles.write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": None, "properties": {"tile": TILE}}]}))

    cfg = {"project": {"huc4": "0208"}, "nhdplushr": {
        "url": _NHD.format("0208"),
        "nhdarea_ftypes": [460, 445, 336],
        "nhdwaterbody_ftypes": [390, 436, 493],
        "min_waterbody_m2": 10000,
        "neighbor_urls": [_NHD.format("0206")] if neighbours else []}}
    monkeypatch.setattr(wm.dp, "path", lambda *p: tmp_path.joinpath(*p))
    monkeypatch.setattr(wm.dp, "output_tiles_geojson", lambda cfg=None: tiles)
    return cfg


def test_neighbour_estuary_enters_the_mask_clipped_to_tile_extent(tmp_path, monkeypatch):
    # bug: own-GDB-only mask (the Tangier Sound failure), or the neighbour's
    # whole HU4 dragged in instead of a tile-extent clip
    from shapely.geometry import Point

    water = wm.nhd_water_polys(_setup(tmp_path, monkeypatch)).union_all()
    assert water.contains(Point(-75.95, 37.85))       # the sound
    assert water.contains(Point(-75.795, 37.955))     # own lake still there
    w, s, e, n = water.bounds
    assert w >= -76.011 and e <= -75.739 and s >= 37.739 and n <= 38.011
    assert not water.contains(Point(-77.45, 39.05))


def test_neighbour_lakes_and_rivers_are_not_imported(tmp_path, monkeypatch):
    # bug: neighbour FTypes default to the basin's full list, so every lake
    # and river across a basin line changes the mask (and the recompose set)
    from shapely.geometry import Point

    water = wm.nhd_water_polys(_setup(tmp_path, monkeypatch)).union_all()
    assert not water.contains(Point(-75.845, 37.855))   # neighbour lake
    assert not water.contains(Point(-75.845, 37.925))   # neighbour river


def test_without_neighbours_the_sound_stays_dry(tmp_path, monkeypatch):
    # guards the fixture itself: the sound is only water via the neighbour
    from shapely.geometry import Point

    water = wm.nhd_water_polys(_setup(tmp_path, monkeypatch, neighbours=False))
    assert not water.union_all().contains(Point(-75.95, 37.85))


def test_own_gdb_is_chosen_by_name_not_sort_order(tmp_path, monkeypatch):
    # bug: `sorted(rglob("*.gdb"))[0]` -- "NHDPLUS_H_0206..." under
    # neighbors/ sorts before nothing here, but a neighbour extracted beside
    # the own GDB (or an older HU4 left in the dir) would be picked silently
    cfg = _setup(tmp_path, monkeypatch)
    raw = tmp_path / "data" / "raw" / "nhdplushr"
    _gdb(raw / "AAA_decoy.gdb")
    gdb = wm._extract_gdb(raw / "NHDPLUS_H_0208_HU4_GDB.zip")
    assert gdb.name == "NHDPLUS_H_0208_HU4_GDB.gdb"
    del cfg
