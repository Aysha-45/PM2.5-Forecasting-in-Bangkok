"""SC2 map (same design as the SC3 / SC4 gain maps): for every zone, the change in test MSE from federation,
gain = Local MSE - FedProx (mu = 0.1) MSE (mean over 4 seeds), rows = BMA / OpenAQ, columns = 1 h / 6 h / 24 h.
Per-zone results, fixed test data, final epoch / round (no training):
  1 h  : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse; Local BMA h8, Local OpenAQ and FL h16 b32 lr 0.01 dr 0.3)
  6/24 h: scenario-2/sc2_fixed_test/horizons/h{6,24}/local_s*_{org}/ and fl_s*_mu0.1/ (test_mse)
District polygons: geoBoundaries THA ADM2 2019 (Royal Thai Survey Department / OCHA ROAP, CC BY 3.0 IGO).

    cd <project> && python3 -u scenario-2/plot_sc2_gain_map.py --no_shade --improve_only --improved_dots_only --no_labels \
        2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_gain_map.log
-> scenario-2/sc2_fixed_test/plots/sc2_gain_map_mu0.1.{png,csv}
"""
import argparse
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import FuncNorm, Normalize
from matplotlib.ticker import MaxNLocator

_p = argparse.ArgumentParser()
_p.add_argument("--metric", choices=("mse",), default="mse")          # 1 h per-zone file has MSE only
_p.add_argument("--no_shade", action="store_true", help="district outlines only, no colour fill")
_p.add_argument("--improve_only", action="store_true", help="panel title gives only the number of zones FL improves")
_p.add_argument("--improved_dots_only", action="store_true",
                help="colour (blue) and label only zones FL improves; the others are small grey dots without a label")
_p.add_argument("--error_level", action="store_true",
                help="colour = the FL model's own test error per zone (FedProx mu 0.1), not the change vs Local")
_p.add_argument("--no_labels", action="store_true", help="no text next to the dots (no zone id, no value)")
_p.add_argument("--value_labels", action="store_true", help="label each dot with its change (Local - FL) instead of the zone id")
_a = _p.parse_args()
METRIC = _a.metric
COL = f"test_{METRIC}"
UNIT = r"($\mu$g/m$^3$)$^2$" if METRIC == "mse" else r"$\mu$g/m$^3$"
MU = "0.1"
F = "scenario-2/sc2_fixed_test/"
OUT = f"{F}plots/sc2_gain_map_mu{MU}"
if _a.error_level:
    OUT = f"{F}plots/sc2_fl_{METRIC}_map_mu{MU}"
E1 = pd.read_csv(F + "eval_per_zone_seed.csv")
Z = pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone")   # no, name, group, coords
SEEDS = ("7", "42", "123", "2024")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def per_zone(h, org, s, mu):
    if h == 1:
        m = "Local" if mu is None else f"FedProx mu={mu}"
        d = E1[(E1.org == org) & (E1.method == m) & (E1.seed == int(s))].set_index("zone").new_mse
    elif mu is None:
        d = pd.read_csv(F + f"horizons/h{h}/local_s{s}_{org}/{org}_local_per_district_mae.csv").set_index("district")[COL]
    else:
        d = pd.read_csv(F + f"horizons/h{h}/fl_s{s}_mu{mu}/per_location_fedavg_summary.csv")
        d = d[d.org == org].set_index("location")[COL]
    assert len(d) == 50 and set(d.index) == set(Z.index), (h, org, s, mu, len(d))
    return d


rows = []
for h in (1, 6, 24):
    for org in ("bma", "openaq"):
        loc = sum(per_zone(h, org, s, None) for s in SEEDS) / 4
        fl = sum(per_zone(h, org, s, MU) for s in SEEDS) / 4
        rows += [{"horizon": h, "client": org, "zone": z, "no": Z.no[z], "group": Z.group[z], "local": loc[z],
                  "fl": fl[z], "gain": loc[z] - fl[z]} for z in Z.index]
T = pd.DataFrame(rows); T.round(3).to_csv(f"{OUT}.csv", index=False)


def pts(lat, lon):
    return gpd.GeoSeries(gpd.points_from_xy(Z[lon], Z[lat]), crs="EPSG:4326").to_crs(epsg=3857).set_axis(Z.index)


P = {"bma": pts("bma_lat", "bma_lon"), "openaq": pts("openaq_lat", "openaq_lon")}
GEO = {"Watthana": "Vadhana"}                                  # our district name -> geoBoundaries shapeName
B = gpd.read_file("scenario-3/boundaries/tha_adm2.geojson").to_crs(epsg=3857)
B = B[B.shapeName.isin([GEO.get(n, n) for n in Z.name])].copy()
_c = B.geometry.centroid.to_crs(epsg=4326)                       # same name elsewhere in Thailand: keep Bangkok only
B = B[_c.x.between(100.3, 101.0).values & _c.y.between(13.45, 14.0).values].copy()
B["zone"] = B.shapeName.map({GEO.get(n, n): z for z, n in Z.name.items()})
assert len(B) == 50 and B.zone.notna().all(), (len(B), sorted(set(GEO.get(n, n) for n in Z.name) - set(B.shapeName)))
B = B.set_index("zone"); B["group"] = Z.group
GB = B.dissolve(by="group")                                      # group outlines
# one colour per district group, the same in every panel; no reds (red = improvement). Each outline is drawn 250 m
# inside its group so the two colours of a shared border both stay visible.
GCOL = {"Central Bangkok": "#1f5fbf", "Northern Bangkok": "#7a3db8", "Eastern Bangkok": "#c2389e",
        "Southern Bangkok": "#2e8b3a", "Northern Thonburi": "#1aa5b8", "Southern Thonburi": "#c99a06"}
assert set(GCOL) == set(GB.index)
GB_IN = GB.geometry.buffer(-250)
x0, y0, x1, y1 = B.total_bounds
px, py = (x1 - x0) * 0.03, (y1 - y0) * 0.03
halo = [pe.withStroke(linewidth=2, foreground="white")]
from matplotlib.colors import LinearSegmentedColormap
BLUES = LinearSegmentedColormap.from_list("reds_vis", plt.get_cmap("Reds")(np.linspace(0.25, 1.0, 256)))   # improved zones:
# light red (small gain) -> dark red (large gain); no near-white

fig, axes = plt.subplots(2, 3, figsize=(17, 9.6), facecolor="white")
for j, h in enumerate((1, 6, 24)):
    step = 5 if METRIC == "mse" else 0.5
    vmax = float(np.ceil(np.percentile(T[T.horizon == h].gain.abs(), 90) / step) * step)   # same scale for both clients
    norm = FuncNorm((lambda v: np.sign(v) * np.sqrt(np.abs(v)), lambda v: np.sign(v) * v ** 2),
                    vmin=-vmax, vmax=vmax)                                  # signed square root, 0 = white
    pnorm = Normalize(vmin=0, vmax=vmax)              # improved only: linear, so the colour bar ticks are evenly spaced
    if _a.error_level:                                 # FL error level, same scale for both clients at this horizon
        estep = 1 if METRIC == "mae" else 10
        elo = float(np.floor(T[T.horizon == h].fl.min() / estep) * estep)
        ehi = float(np.ceil(T[T.horizon == h].fl.max() / estep) * estep)
        enorm = Normalize(vmin=elo, vmax=ehi)
    for i, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        ax = axes[i, j]
        d = T[(T.horizon == h) & (T.client == org)].set_index("zone").loc[Z.index]
        if _a.no_shade:                                                           # district outlines only
            B.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.4, zorder=2)
        else:
            B.assign(gain=d.gain).plot(ax=ax, column="gain", cmap="RdBu", norm=norm, alpha=0.22, edgecolor="#9a9a9a",
                                       linewidth=0.4, zorder=2)                   # light shade of each district
        for g, geom in GB_IN.items():                                             # district groups, one colour each
            gpd.GeoSeries([geom], crs=GB.crs).boundary.plot(ax=ax, color=GCOL[g], linewidth=1.6, zorder=2.5)
        if _a.error_level:
            sc = ax.scatter(P[org].x, P[org].y, c=d.fl, cmap=BLUES, norm=enorm, s=80, ec="#1f1f1f", lw=0.7, zorder=3)
        elif _a.improved_dots_only:
            up = d.gain > 0
            ax.scatter(P[org].x[~up.values], P[org].y[~up.values], s=22, c="#d0d0d0", ec="#8a8a8a", lw=0.5, zorder=3)
            sc = ax.scatter(P[org].x[up.values], P[org].y[up.values], c=d.gain[up], cmap=BLUES, norm=pnorm, s=80,
                            ec="#1f1f1f", lw=0.7, zorder=3.5)
        else:
            sc = ax.scatter(P[org].x, P[org].y, c=d.gain, cmap="RdBu", norm=norm, s=80, ec="#1f1f1f", lw=0.7, zorder=3)
        for z in ([] if _a.no_labels else Z.index):
            if _a.improved_dots_only and not d.gain[z] > 0:
                continue
            lab = f"{d.gain[z]:+.1f}" if _a.value_labels else str(Z.no[z])
            ax.annotate(lab, (P[org].x[z], P[org].y[z]), xytext=(5, 5), textcoords="offset points",
                        fontsize=6.0 if _a.value_labels else 6.5, color="#1f1f1f", zorder=4, path_effects=halo)
        ax.set_xlim(x0 - px, x1 + px); ax.set_ylim(y0 - py, y1 + py)
        cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution=False)
        ax.set_axis_off()
        n_up, n_dn = int((d.gain > 0).sum()), int((d.gain < 0).sum())
        if _a.error_level:
            ax.set_title(f"{title}, {h}-hour horizon\nmean FL {METRIC.upper()} {d.fl.mean():.2f} {UNIT}", fontsize=11.5,
                         fontweight="bold")
            print(f"{title:6s} {h:>2d} h: FL {METRIC} mean {d.fl.mean():.2f}, min {d.fl.min():.2f} ({Z.name[d.fl.idxmin()]}), "
                  f"max {d.fl.max():.2f} ({Z.name[d.fl.idxmax()]})")
        else:
            ax.set_title(f"{title}, {h}-hour horizon\nFL improves {n_up} zones" + ("" if _a.improve_only else f", reduces {n_dn}"),
                         fontsize=11.5, fontweight="bold")
        print(f"{title:6s} {h:>2d} h: FL improves {n_up}/50 zones; mean gain {d.gain.mean():+.2f}; "
              f"min {d.gain.min():+.2f} max {d.gain.max():+.2f}")
    if _a.error_level:
        cb = fig.colorbar(sc, ax=axes[:, j], orientation="horizontal", fraction=0.035, pad=0.03, aspect=30)
        tk = [t for t in MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(elo, ehi) if elo <= t <= ehi]
        cb.set_ticks(tk); cb.set_ticklabels([f"{t:g}" for t in tk])
        cb.set_label(f"Test {METRIC.upper()} of the FL prediction {UNIT}" + "\n" + "darker red = higher error", fontsize=10)
    elif _a.improved_dots_only:
        cb = fig.colorbar(sc, ax=axes[:, j], orientation="horizontal", fraction=0.035, pad=0.03, aspect=30, extend="max")
        tk = [t for t in MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]).tick_values(0, vmax) if 0 <= t <= vmax]
        cb.set_ticks(tk); cb.set_ticklabels([f"{t:g}" for t in tk])          # e.g. 0 5 10 15 20
        cb.set_label(f"Reduction in {METRIC.upper()} by FL {UNIT}" + "\n"
                     + "darker red = larger improvement;  grey dot = no improvement", fontsize=10)
    else:
        cb = fig.colorbar(sc, ax=axes[:, j], orientation="horizontal", fraction=0.035, pad=0.03, aspect=30, extend="both")
        cb.set_ticks([-vmax, -vmax / 2, 0, vmax / 2, vmax])              # five ticks, no overlap on the sqrt scale
        cb.set_label(f"Local {METRIC.upper()} $-$ FL {METRIC.upper()} {UNIT}" + "\n" + "blue: FL improves   red: FL reduces performance",
                     fontsize=9.5)
fig.suptitle((f"SC2: test {METRIC.upper()} of the FL prediction per zone, FedProx ($\\mu$ = {MU}) (mean over 4 seeds)"
              if _a.error_level else
              f"SC2: change in test {METRIC.upper()} from federation per zone, FedProx ($\\mu$ = {MU}) vs Local (mean over 4 seeds)"),
             fontweight="bold", fontsize=13, y=0.995)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=GCOL[g], lw=2.2, label=g) for g in
                    ("Central Bangkok", "Northern Bangkok", "Eastern Bangkok", "Southern Bangkok", "Northern Thonburi",
                     "Southern Thonburi")], loc="upper center", ncol=6, fontsize=10, frameon=False,
           bbox_to_anchor=(0.5, 0.965), title="District groups", title_fontsize=10)
for ext in ("png",):              # PNG only
    fig.savefig(f"{OUT}.{ext}", dpi=250, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf/.csv")
