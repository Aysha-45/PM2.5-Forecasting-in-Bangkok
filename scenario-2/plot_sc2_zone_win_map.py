"""SC2 map: for every one of the 50 zones, does FL (FedProx mu = 0.1, fixed from the 1 h tuning) have a lower test
MSE than Local? Green = FL better (darker = larger reduction, in % of Local's MSE; one colour scale for all panels),
grey = Local better. Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h. Zone MSE = mean over 4 seeds. Saved results only:
  1 h   : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse)
  6/24 h: scenario-2/sc2_fixed_test/horizons/h{H}/local_s*_{org}/, fl_s*_mu0.1/ (test_mse)
Boundaries: geoBoundaries THA ADM2 (--boundaries), zone names from scenario-1/plots_paper/station_map_zone_numbers.csv.

    cd <project> && python3 -u scenario-2/plot_sc2_zone_win_map.py --boundaries <tha_adm2.geojson> \
        2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_zone_win_map_mu0.1.log
-> scenario-2/sc2_fixed_test/plots/sc2_zone_win_map_mu0.1.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, LinearSegmentedColormap

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--mu", default="0.1")
_p.add_argument("--style", default="polygons", choices=("polygons", "circles"),
                help="circles: one round marker per zone at that client's station; district outlines faint behind")
_p.add_argument("--size", type=float, default=200, help="circle marker area (points^2)")
_p.add_argument("--boundaries", default=str(P / "scenario-3/boundaries/tha_adm2.geojson"))
a = _p.parse_args()
F = P / "scenario-2/sc2_fixed_test"
SEEDS = (7, 42, 123, 2024)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
E = pd.read_csv(F / "eval_per_zone_seed.csv")


def zone_mse(H, org, fl):
    if H == 1:
        m = f"FedProx mu={a.mu}" if fl else "Local"
        d = E[(E.org == org) & (E.method == m)]; assert d.zone.nunique() == 50 and d.seed.nunique() == 4
        return d.groupby("zone").new_mse.mean()
    v = []
    for s in SEEDS:
        if fl:
            d = pd.read_csv(F / f"horizons/h{H}/fl_s{s}_mu{a.mu}/per_location_fedavg_summary.csv")
            v.append(d[d.org == org].set_index("location").test_mse)
        else:
            v.append(pd.read_csv(F / f"horizons/h{H}/local_s{s}_{org}/{org}_local_per_district_mae.csv").set_index("district").test_mse)
    assert all(len(x) == 50 for x in v)
    return sum(v) / 4


rows = []
for H in (1, 6, 24):
    for org in ("bma", "openaq"):
        L, Fm = zone_mse(H, org, False), zone_mse(H, org, True)
        rows += [{"horizon_h": H, "client": org, "zone": z, "local_mse": L[z], "fl_mse": Fm[z],
                  "pct": 100 * (L[z] - Fm[z]) / L[z]} for z in L.index]
T = pd.DataFrame(rows)

Z = pd.read_csv(P / "scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone")
GEO = {"Watthana": "Vadhana"}
B = gpd.read_file(a.boundaries).to_crs(epsg=3857)
B = B[B.shapeName.isin([GEO.get(n, n) for n in Z.name])].copy()
_c = B.geometry.centroid.to_crs(epsg=4326)
B = B[_c.x.between(100.3, 101.0).values & _c.y.between(13.45, 14.0).values].copy()
B["zone"] = B.shapeName.map({GEO.get(n, n): z for z, n in Z.name.items()})
assert len(B) == 50 and B.zone.notna().all()
B = B.set_index("zone")
assert set(B.index) == set(T.zone), set(B.index) ^ set(T.zone)
x0, y0, x1, y1 = B.total_bounds
if a.style == "circles":                   # include every station of both clients (some lie just outside the districts)
    _s = pd.concat([gpd.GeoSeries(gpd.points_from_xy(Z[f"{o}_lon"], Z[f"{o}_lat"]), crs=4326).to_crs(epsg=3857) for o in ("bma", "openaq")])
    x0, y0, x1, y1 = min(x0, _s.x.min()), min(y0, _s.y.min()), max(x1, _s.x.max()), max(y1, _s.y.max())
px, py = (x1 - x0) * 0.03, (y1 - y0) * 0.03
GREENS = LinearSegmentedColormap.from_list("g", plt.get_cmap("Greens")(np.linspace(0.25, 1.0, 256)))
vmax = float(np.ceil(T.pct.clip(lower=0).quantile(0.95) / 5) * 5)
norm = Normalize(0, vmax)
FS = 22
fig, axes = plt.subplots(2, 3, figsize=(21, 12.5), facecolor="white")
for j, H in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        d = T[(T.horizon_h == H) & (T.client == org)].set_index("zone")
        g = B.assign(pct=d.pct)
        up = g.pct > 0
        if a.style == "polygons":
            g[~up].plot(ax=ax, color="#cfcfcf", edgecolor="white", linewidth=0.6, zorder=2)
            if up.any():
                g[up].plot(ax=ax, column="pct", cmap=GREENS, norm=norm, edgecolor="white", linewidth=0.6, zorder=2)
        else:
            B.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.5, zorder=2)
            pts = gpd.GeoSeries(gpd.points_from_xy(Z.loc[g.index, f"{org}_lon"], Z.loc[g.index, f"{org}_lat"]),
                                index=g.index, crs=4326).to_crs(epsg=3857)
            gx, gy = pts.x, pts.y
            ax.scatter(gx[~up], gy[~up], s=a.size, color="#bdbdbd", edgecolor="#555555", linewidth=0.8, zorder=3)
            if up.any():
                ax.scatter(gx[up], gy[up], s=a.size, c=g.pct[up], cmap=GREENS, norm=norm, edgecolor="#1a1a1a",
                           linewidth=0.8, zorder=4)
        ax.set_xlim(x0 - px, x1 + px); ax.set_ylim(y0 - py, y1 + py)
        cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution=False)
        ax.set_axis_off()
        n = int(up.sum())
        ax.set_title(f"{title}, {H}-hour horizon\nFedProx (μ = {a.mu}) beats Local in {n}/50 zones", fontsize=FS - 3, fontweight="bold")
        print(f"{title:6s} {H:2d} h: FL better in {n}/50 zones; median change {d.pct.median():+.1f} %")
fig.subplots_adjust(hspace=0.2, wspace=0.12)
sm = plt.cm.ScalarMappable(cmap=GREENS, norm=norm)
cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.03, aspect=50, extend="max")
cb.set_label("Relative MSE reduction of FedProx vs Local (%)  =  (MSE$_{Local}$ $-$ MSE$_{FedProx}$) / MSE$_{Local}$ $\\times$ 100;"
             + ("  grey circle = Local better" if a.style == "circles" else "  grey = Local better"), fontsize=FS)
cb.ax.tick_params(labelsize=FS)
fig.text(0.5, 0.005, f"FedProx (μ = {a.mu}), selected at 1 h and kept fixed for 6 h and 24 h. Zone MSE = mean over 4 seeds. Not MAPE."
         + (" One circle per zone at the client's station." if a.style == "circles" else ""),
         ha="center", fontsize=FS, style="italic")
OUT = F / "plots" / (f"sc2_zone_win_map_mu{a.mu}" + ("_circles" if a.style == "circles" else ""))
T.round(4).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=220, bbox_inches="tight", facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
