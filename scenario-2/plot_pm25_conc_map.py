"""Real measured PM2.5 concentration per zone, test period 1 Jan - 31 Mar 2026: mean of the observed hourly values
(missing hours and stuck-12 h runs masked out, as in the training data), BMA (left) and OpenAQ (right), each client's
dot at its own station. Same map style as the SC3 / SC4 gain maps: grey basemap, district outlines, the six district
groups in fixed colours, light -> dark red = low -> high PM2.5; one shared colour scale for both clients. No models.
Data: scenario-2/sc2_fixed_test/prepared/{org}_data.npz (fixed data, ug/m3). District polygons: geoBoundaries THA ADM2
2019 (Royal Thai Survey Department / OCHA ROAP, CC BY 3.0 IGO), scenario-3/boundaries/tha_adm2.geojson.

    cd <project> && python3 -u scenario-2/plot_pm25_conc_map.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/pm25_conc_map_test.log
-> scenario-2/sc2_fixed_test/plots/pm25_conc_map_test.{png,pdf,csv}
"""
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

PREP = "scenario-2/sc2_fixed_test/prepared"
OUT = "scenario-2/sc2_fixed_test/plots/pm25_conc_map_test"
T0, T1 = "2026-01-01", "2026-04-01"
Z = pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

rows = []
for org in ("bma", "openaq"):
    d = np.load(f"{PREP}/{org}_data.npz", allow_pickle=True)
    t = pd.to_datetime(pd.read_csv(f"{PREP}/{org}_timestamps.csv").iloc[:, 0])
    sel = ((t >= T0) & (t < T1)).values
    f = list(d["features"]).index("PM2.5")
    pm = np.where(d["mask"][sel][:, :, f], d["data"][sel][:, :, f], np.nan)
    st = [str(s) for s in d["stations"]]
    assert set(st) == set(Z.index) and sel.sum() == 2160
    for k, z in enumerate(st):
        rows.append({"client": org, "zone": z, "no": Z.no[z], "group": Z.group[z], "mean_pm25": np.nanmean(pm[:, k]),
                     "observed_hours": int(np.isfinite(pm[:, k]).sum())})
T = pd.DataFrame(rows); T.round(3).to_csv(f"{OUT}.csv", index=False)

GEO = {"Watthana": "Vadhana"}
B = gpd.read_file("scenario-3/boundaries/tha_adm2.geojson").to_crs(epsg=3857)
B = B[B.shapeName.isin([GEO.get(n, n) for n in Z.name])].copy()
_c = B.geometry.centroid.to_crs(epsg=4326)
B = B[_c.x.between(100.3, 101.0).values & _c.y.between(13.45, 14.0).values].copy()
B["zone"] = B.shapeName.map({GEO.get(n, n): z for z, n in Z.name.items()})
assert len(B) == 50 and B.zone.notna().all()
B = B.set_index("zone"); B["group"] = Z.group
GB = B.dissolve(by="group")
GCOL = {"Central Bangkok": "#1f5fbf", "Northern Bangkok": "#7a3db8", "Eastern Bangkok": "#c2389e",
        "Southern Bangkok": "#2e8b3a", "Northern Thonburi": "#1aa5b8", "Southern Thonburi": "#c99a06"}
GB_IN = GB.geometry.buffer(-250)
x0, y0, x1, y1 = B.total_bounds
px, py = (x1 - x0) * 0.03, (y1 - y0) * 0.03
REDS = LinearSegmentedColormap.from_list("reds_vis", plt.get_cmap("Reds")(np.linspace(0.15, 1.0, 256)))
lo, hi = np.floor(T.mean_pm25.min() / 5) * 5, np.ceil(T.mean_pm25.max() / 5) * 5      # shared scale, both clients
norm = Normalize(vmin=lo, vmax=hi)

fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), facecolor="white")
for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
    d = T[T.client == org].set_index("zone").loc[Z.index]
    p = gpd.GeoSeries(gpd.points_from_xy(Z[f"{org}_lon"], Z[f"{org}_lat"]), crs="EPSG:4326").to_crs(epsg=3857)
    B.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.4, zorder=2)
    for g, geom in GB_IN.items():
        gpd.GeoSeries([geom], crs=GB.crs).boundary.plot(ax=ax, color=GCOL[g], linewidth=1.6, zorder=2.5)
    sc = ax.scatter(p.x, p.y, c=d.mean_pm25.values, cmap=REDS, norm=norm, s=85, ec="#1f1f1f", lw=0.7, zorder=3)
    ax.set_xlim(x0 - px, x1 + px); ax.set_ylim(y0 - py, y1 + py)
    cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution=False)
    ax.set_axis_off()
    ax.set_title(f"{title}: mean {d.mean_pm25.mean():.1f} " + r"$\mu$g/m$^3$" +
                 f" (zones {d.mean_pm25.min():.1f}$-${d.mean_pm25.max():.1f})", fontsize=12, fontweight="bold")
    print(f"{title:6s}: mean of zone means {d.mean_pm25.mean():.2f}, min {d.mean_pm25.min():.2f} "
          f"({Z.name[d.mean_pm25.idxmin()]}), max {d.mean_pm25.max():.2f} ({Z.name[d.mean_pm25.idxmax()]})")
cb = fig.colorbar(sc, ax=axes, orientation="horizontal", fraction=0.05, pad=0.04, aspect=40)
tk = [t for t in MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi) if lo <= t <= hi]
cb.set_ticks(tk); cb.set_ticklabels([f"{t:g}" for t in tk])
cb.set_label(r"Mean measured PM$_{2.5}$ concentration ($\mu$g/m$^3$), 1 Jan $-$ 31 Mar 2026" + "\n"
             + "darker red = higher PM$_{2.5}$", fontsize=10.5)
fig.legend(handles=[Line2D([], [], color=GCOL[g], lw=2.2, label=g) for g in
                    ("Central Bangkok", "Northern Bangkok", "Eastern Bangkok", "Southern Bangkok", "Northern Thonburi",
                     "Southern Thonburi")], loc="upper center", ncol=6, fontsize=10, frameon=False,
           bbox_to_anchor=(0.5, 0.93), title="District groups", title_fontsize=10)
for ext in ("png",):              # PNG only
    fig.savefig(f"{OUT}.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf/.csv")
