"""Overview plot of one buffered NetCDF tile and the product tiles that built it.

Port of /global/cfs/cdirs/m4457/CUDEM_download/plot_cudem_tile.py (same 3x3
layout, colour map, buffer shading and legend): centre panel = the NetCDF
field with each source tile's footprint dashed; surrounding panels = the
neighbouring source GeoTIFFs at their geographic positions, with the NetCDF
extent dotted and the native tile in red. The source tiles are read from the
region product instead of a CUDEM download cache, and the neighbour list
comes from the file's `contributing_tiles` attribute.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np


def _make_topobathy_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    nodes = [
        (0.00, (0.08, 0.18, 0.50)),   # deep water
        (0.35, (0.25, 0.60, 0.82)),   # shallow water
        (0.48, (0.72, 0.90, 0.97)),   # near-shore water
        (0.50, (0.70, 0.88, 0.62)),   # intertidal / near-zero land
        (0.60, (0.40, 0.72, 0.30)),   # low land
        (0.78, (0.60, 0.50, 0.22)),   # mid land
        (1.00, (0.82, 0.74, 0.62)),   # high land
    ]
    pos, col = zip(*nodes)
    return LinearSegmentedColormap.from_list("topobathy", list(zip(pos, col)))


def _read_tif(path: Path, step: int):
    """GeoTIFF downsampled by `step` (average); rows flipped to S->N."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as ds:
        out_h, out_w = max(1, ds.height // step), max(1, ds.width // step)
        data = ds.read(1, out_shape=(out_h, out_w),
                       resampling=Resampling.average).astype(np.float64)
        nodata, b = ds.nodata, ds.bounds
    if nodata is not None:
        data[data == nodata] = np.nan
    return data[::-1, :], b.left, b.bottom, b.right, b.top


def _make_norm(lo: float, hi: float, topo_cmap):
    from matplotlib.colors import Normalize, TwoSlopeNorm
    if lo < 0 < hi:
        return TwoSlopeNorm(vmin=lo, vcenter=0.0, vmax=hi), topo_cmap
    if hi <= 0:
        return Normalize(vmin=lo, vmax=hi), "Blues_r"
    return Normalize(vmin=lo, vmax=hi), "terrain"


def _geo_aspect(lon0, lat0, lon1, lat1) -> float:
    lat_mid = (lat0 + lat1) / 2.0
    return (lon1 - lon0) / ((lat1 - lat0) * np.cos(np.radians(lat_mid)))


def _outline(ax, lon0, lat0, lon1, lat1, *, color, lw, ls, zorder):
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((lon0, lat0), lon1 - lon0, lat1 - lat0, linewidth=lw,
                           edgecolor=color, facecolor="none", linestyle=ls, zorder=zorder))


def plot_tile(nc_file: Path, tif_paths: list[Path], output: Path, *,
              label: str, dpi: int = 150, downsample: int = 8) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.gridspec as gridspec
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import xarray as xr
    from matplotlib.patches import Rectangle

    topo_cmap = _make_topobathy_cmap()
    with xr.open_dataset(nc_file, engine="netcdf4") as ds:
        step = downsample
        elev_disp = ds["elevation"].values[::step, ::step]
        lons_nc, lats_nc = ds["lon"].values, ds["lat"].values
        attrs = dict(ds.attrs)

    nc_lon0, nc_lon1 = float(lons_nc[0]), float(lons_nc[-1])
    nc_lat0, nc_lat1 = float(lats_nc[0]), float(lats_nc[-1])

    tile_size = float(attrs.get("tile_size_deg", 0.25))
    t_lon0 = float(attrs["tile_sw_lon_deg"]); t_lon1 = t_lon0 + tile_size
    t_lat0 = float(attrs["tile_sw_lat_deg"]); t_lat1 = t_lat0 + tile_size
    overlap_km = attrs.get("overlap_km")
    v_datum = attrs.get("vertical_datum", "?")
    v_off = float(attrs.get("vertical_offset_m", 0.0))

    # one normalisation (from the NetCDF) for every panel
    lo = float(np.nanpercentile(elev_disp, 2))
    hi = float(np.nanpercentile(elev_disp, 98))
    norm, cmap = _make_norm(lo, hi, topo_cmap)
    cmap = copy.copy(plt.get_cmap(cmap) if isinstance(cmap, str) else cmap)
    cmap.set_bad(color="0.82")

    tif_records = []
    for p in tif_paths:
        data, lo0, la0, lo1, la1 = _read_tif(p, step)
        tif_records.append((p.name, data, lo0, la0, lo1, la1))
    n_tifs = len(tif_records)
    colours = plt.cm.tab10(np.linspace(0.0, 0.9, max(n_tifs, 1)))

    def _gpos(lo0, la0, lo1, la1):
        lc, bc = (lo0 + lo1) / 2, (la0 + la1) / 2
        col = 0 if lc < t_lon0 else (2 if lc > t_lon1 else 1)
        row = 0 if bc > t_lat1 else (2 if bc < t_lat0 else 1)
        return row, col

    grid = {}
    for i, (name, data_tif, lo0, la0, lo1, la1) in enumerate(tif_records):
        r, c = _gpos(lo0, la0, lo1, la1)
        if (r, c) != (1, 1) and (r, c) not in grid:
            grid[(r, c)] = (i, name, data_tif, lo0, la0, lo1, la1)

    cell_h = 3.0
    cell_w = cell_h * _geo_aspect(t_lon0, t_lat0, t_lon1, t_lat1)
    fig = plt.figure(figsize=(3 * cell_w, 3 * cell_h))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.50, wspace=0.35)

    ax_main = fig.add_subplot(gs[1, 1])
    ax_main.set_facecolor("0.82")
    ax_main.imshow(elev_disp, extent=[nc_lon0, nc_lon1, nc_lat0, nc_lat1], cmap=cmap,
                   norm=norm, origin="lower", aspect="auto", interpolation="bilinear",
                   zorder=1)
    nc_w, nc_h = nc_lon1 - nc_lon0, nc_lat1 - nc_lat0
    for x0, y0, w, h in [(nc_lon0, nc_lat0, nc_w, t_lat0 - nc_lat0),
                         (nc_lon0, t_lat1, nc_w, nc_lat1 - t_lat1),
                         (nc_lon0, t_lat0, t_lon0 - nc_lon0, tile_size),
                         (t_lon1, t_lat0, nc_lon1 - t_lon1, tile_size)]:
        if w > 0 and h > 0:
            ax_main.add_patch(Rectangle((x0, y0), w, h, linewidth=0, facecolor="gold",
                                        alpha=0.25, hatch="////", edgecolor="goldenrod",
                                        zorder=2))
    _outline(ax_main, t_lon0, t_lat0, t_lon1, t_lat1, color="crimson", lw=2.5, ls="-", zorder=5)
    for i, (name, _, lo0, la0, lo1, la1) in enumerate(tif_records):
        _outline(ax_main, lo0, la0, lo1, la1, color=colours[i], lw=1.8, ls="--", zorder=4)
    _outline(ax_main, nc_lon0, nc_lat0, nc_lon1, nc_lat1, color="black", lw=1.8, ls=":", zorder=5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_main, pad=0.02, shrink=0.92)
    short = v_datum.split(" (")[0].split(" =")[0]      # "MSL (open-coast..." -> "MSL"
    cbar.set_label(f"Elevation (m, {short})", fontsize=9)

    handles = [mpatches.Patch(edgecolor="crimson", facecolor="none", linewidth=2.5,
                              label=f"Native tile  ({t_lon0:+.2f}°, {t_lat0:+.2f}°)"),
               mpatches.Patch(edgecolor="black", facecolor="none", linewidth=1.8,
                              linestyle=":", label="NetCDF extent"
                              + (f"  (+{float(overlap_km):.1f} km)" if overlap_km is not None else ""))]
    if overlap_km is not None:
        handles.append(mpatches.Patch(facecolor="gold", edgecolor="goldenrod", alpha=0.55,
                                      hatch="////", label=f"Overlap buffer (~{float(overlap_km):.1f} km)"))
    for i, (name, *_) in enumerate(tif_records):
        handles.append(mpatches.Patch(edgecolor=colours[i], facecolor="none", linestyle="--",
                                      linewidth=1.8, label=name))
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4), fontsize=7.5,
               framealpha=0.88, title="Boundaries", title_fontsize=8.5,
               bbox_to_anchor=(0.5, 0.0))

    ax_main.set_xlabel("Longitude (°)", fontsize=9)
    ax_main.set_ylabel("Latitude (°)", fontsize=9)
    ax_main.set_xlim(nc_lon0, nc_lon1)
    ax_main.set_ylim(nc_lat0, nc_lat1)
    ax_main.tick_params(labelsize=8)
    title = f"{label} 1/9″  ·  {nc_file.name}"
    if overlap_km is not None:
        title += f"\nNative tile ({t_lon0:+.2f}°, {t_lat0:+.2f}°)  +  {float(overlap_km):.1f} km overlap"
    if n_tifs and v_off != 0.0:
        # (the CUDEM script put this note at the figure foot, under the legend)
        title += f"\n{short} = NAVD88 {v_off:+.2f} m; source panels NAVD88"
    ax_main.set_title(title, fontsize=10, pad=8)

    for (gr, gc), (i, name, data_tif, lo0, la0, lo1, la1) in grid.items():
        ax = fig.add_subplot(gs[gr, gc])
        ax.set_facecolor("0.82")
        ax.imshow(data_tif, extent=[lo0, lo1, la0, la1], cmap=cmap, norm=norm,
                  origin="lower", aspect="auto", interpolation="bilinear", zorder=1)
        _outline(ax, nc_lon0, nc_lat0, nc_lon1, nc_lat1, color="black", lw=1.5, ls=":", zorder=4)
        if lo0 < t_lon1 and lo1 > t_lon0 and la0 < t_lat1 and la1 > t_lat0:
            _outline(ax, t_lon0, t_lat0, t_lon1, t_lat1, color="crimson", lw=1.5, ls="-", zorder=5)
        for spine in ax.spines.values():
            spine.set_edgecolor(colours[i])
            spine.set_linewidth(3.5)
        ax.set_xlim(lo0, lo1)
        ax.set_ylim(la0, la1)
        ax.set_xlabel("Lon (°)", fontsize=7)
        ax.set_ylabel("Lat (°)", fontsize=7)
        ax.tick_params(labelsize=6.5)
        ax.set_title(name.removesuffix(".tif"), fontsize=8, color=colours[i],
                     fontweight="bold", pad=4)

    import warnings
    with warnings.catch_warnings():    # colourbar axes: harmless, as in the original
        warnings.simplefilter("ignore", UserWarning)
        fig.tight_layout()
    fig.subplots_adjust(bottom=0.12)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.stem + ".tmp.png")
    fig.savefig(tmp, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    tmp.rename(output)
    return output
