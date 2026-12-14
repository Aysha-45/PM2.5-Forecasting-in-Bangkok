"""SC4 new (GROUP level) map: for each of the 6 district groups, the change in test error from federation,
gain = Local - FL (mean over 4 seeds), FL = FedProx (default mu 0.1, as the SC3 zone map), default m = 1 (the single
nearest group). Rows = BMA / OpenAQ, columns = 1 h / 6 h / 24 h. Each group area is filled green by its gain
(darker = larger improvement), grey when FL does not improve; the value is printed in the group. One colour scale per
horizon, shared by both clients. Results: sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv.
District polygons: geoBoundaries THA ADM2 2019 (CC BY 3.0 IGO), ../scenario-3/boundaries/tha_adm2.geojson. No training.

    cd sc4_new && python3 -u plot_sc4_new_group_map.py 2>&1 | tee plots/sc4_new_group_map_mae_mu0.1_m1.log
    python3 -u plot_sc4_new_group_map.py --mu 0.01 --m 3 --metric mse
-> plots/sc4_new_group_map_{metric}_mu{mu}_m{m}.{png,csv}   (mu = best by default: per panel the best FL setting)
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
_p = argparse.ArgumentParser()
_p.add_argument("--mu", default="best", choices=("best", "0", "0.01", "0.1", "1.0"),
                help="best (default): per horizon and client the FL setting with the lowest mean-of-6-groups error")
_p.add_argument("--m", type=int, default=1, choices=range(1, 7))
_p.add_argument("--best_m", action="store_true",
                help="each group at ITS OWN best m by the metric, FedProx 0.01 (1 h, 6 h) / 0.1 (24 h), as the time-series "
                     "figures; label = FL error and m")
_p.add_argument("--from_bars", action="store_true",
                help="per panel the (m, FL) bar with the MOST groups where FL beats Local by --metric (the group-win bar "
                     "charts); ties -> lowest mean-of-6-groups error")
_p.add_argument("--chosen", action="store_true",
                help="m and FL setting chosen per panel from the group-win bar charts (CHOSEN below)")
_p.add_argument("--metric", default="mae", choices=("mse", "mae"))
_p.add_argument("--cell", default="", help="ONE cell from a single seed, marked with a dagger: "
                "'horizon,client,group,seed', e.g. '1,bma,Southern Bangkok,42'; written to a separate *_cellseed file")
_p.add_argument("--fs", type=float, default=0, help="one font size for all text, e.g. 25; 0 = original sizes")
_p.add_argument("--values", action="store_true", help="label every group with the actual MSE: FedProx (bold) and (Local) in brackets, instead of the difference")
_p.add_argument("--boundaries", default=str(Path(__file__).resolve().parent.parent / "scenario-3/boundaries/tha_adm2.geojson"),
                help="geoBoundaries THA ADM2 2019 geojson (same dataset, any copy)")
a = _p.parse_args()
F = lambda x: a.fs if a.fs else x                  # font size: --fs overrides every size
FROM_BARS = a.from_bars
if FROM_BARS:
    a.chosen = True
FL = "FedAvg" if a.mu == "0" else f"FedProx {a.mu}"
COL = f"test_{a.metric}"
UNIT = r"($\mu$g/m$^3$)$^2$" if a.metric == "mse" else r"$\mu$g/m$^3$"
OUT = HERE / "plots" / (f"sc4_new_group_map_{a.metric}_from_bars" if FROM_BARS else f"sc4_new_group_map_{a.metric}_chosen" if a.chosen else f"sc4_new_group_map_{a.metric}_best_m" if a.best_m
                        else f"sc4_new_group_map_{a.metric}_mu{a.mu}_m{a.m}")
OUT = OUT.with_name(OUT.name + ("_values" if a.values else ""))
OUT = OUT.with_name(OUT.name + ("_cellseed" if a.cell else "") + (f"_fs{a.fs:g}" if a.fs else ""))
FLB = {1: "FedProx 0.01", 6: "FedProx 0.01", 24: "FedProx 0.1"}
# choice per panel (most groups improved across FL settings, group-win bar charts by MAE):
CHOSEN = {(1, "bma"): (4, "FedProx 0.01"), (1, "openaq"): (5, "FedProx 0.1"),
          (6, "bma"): (3, "FedProx 0.01"), (6, "openaq"): (6, "FedProx 0.01"),
          (24, "bma"): (1, "FedProx 0.1"), (24, "openaq"): (1, "FedProx 0.1")}
OUT.parent.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

RA = pd.read_csv(HERE / "sc4_new_final" / "results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
if FROM_BARS:                                   # per panel: bar with most groups improved, ties -> lowest mean-of-6 error
    CHOSEN = {}
    for h in (1, 6, 24):
        for org in ("bma", "openaq"):
            t = RA[(RA.horizon_h == h) & (RA.client == org)]
            g6 = t[t.group != "ALL 6"]; L = g6[g6.method == "Local"].set_index(["m", "group"])[COL]
            cand = []
            for meth in ("FedAvg", "FedProx 0.01", "FedProx 0.1", "FedProx 1.0"):
                F = g6[g6.method == meth].set_index(["m", "group"])[COL]
                for m, n in (F < L).groupby(level=0).sum().items():
                    allv = float(t[(t.group == "ALL 6") & (t.method == meth) & (t.m == m)][COL].iloc[0])
                    cand.append((int(n), -allv, int(m), meth))
            n, negv, m, meth = max(cand); CHOSEN[(h, org)] = (m, meth)
            ties = sorted([(c[2], c[3], -c[1]) for c in cand if c[0] == n], key=lambda x: x[2])
            print(f"{h:2d} h {org:6s}: chosen m = {m}, {meth} ({n}/6 groups, mean-of-6 {a.metric.upper()} {-negv:.3f}); "
                  f"all bars with {n}/6: " + "; ".join(f"m{x[0]} {x[1]} {x[2]:.3f}" for x in ties))
R0 = RA[RA.m == a.m]
R = R0[R0.group != "ALL 6"]
rows, FLSEL = [], {}
for h in (1, 6, 24):
    for org in ("bma", "openaq"):
        if a.chosen:                                # one m and FL setting per panel
            m, meth = CHOSEN[(h, org)]; FLSEL[(h, org)] = meth
            for g in sorted(R.group.unique()):
                t = RA[(RA.group == g) & (RA.horizon_h == h) & (RA.client == org) & (RA.m == m)].set_index("method")[COL]
                rows.append({"horizon": h, "client": org, "fl_method": meth, "group": g, "m": m, "local": t["Local"],
                             "fl": t[meth], "gain": t["Local"] - t[meth]})
            continue
        if a.best_m:                                # each group at its own best m (FL setting fixed per horizon)
            FLSEL[(h, org)] = FLB[h]
            for g in sorted(R.group.unique()):
                t = RA[(RA.group == g) & (RA.horizon_h == h) & (RA.client == org)]
                f = t[t.method == FLB[h]].set_index("m")[COL]; m = int(f.idxmin())
                l = float(t[(t.method == "Local") & (t.m == m)][COL].iloc[0])
                rows.append({"horizon": h, "client": org, "fl_method": FLB[h], "group": g, "m": m, "local": l,
                             "fl": f[m], "gain": l - f[m]})
            continue
        if a.mu == "best":                          # lowest mean-of-6-groups error among the FL settings
            al = R0[(R0.group == "ALL 6") & (R0.horizon_h == h) & (R0.client == org) & (R0.method != "Local")]
            fsel = al.set_index("method")[COL].idxmin()
        else:
            fsel = FL
        FLSEL[(h, org)] = fsel
        t = R[(R.horizon_h == h) & (R.client == org)]
        loc = t[t.method == "Local"].set_index("group")[COL]; fl = t[t.method == fsel].set_index("group")[COL]
        assert len(loc) == 6 and len(fl) == 6, (h, org)
        rows += [{"horizon": h, "client": org, "fl_method": fsel, "group": g, "local": loc[g], "fl": fl[g],
                  "gain": loc[g] - fl[g]} for g in loc.index]
T = pd.DataFrame(rows)
CELL = None
if a.cell:                                         # replace one group's 4-seed mean by one seed (dagger + footnote)
    c_h, c_org, c_g, c_s = [x.strip() for x in a.cell.split(",")]; c_h, c_s = int(c_h), int(c_s)
    R_ = HERE / f"sc4_new_final/runs/sc4_m{a.m}/h{c_h}"; slug = c_g.lower().replace(" ", "_")
    f1 = pd.read_csv(R_ / f"fl_s{c_s}_mu{a.mu}" / "per_location_fedavg_summary.csv")
    f1 = float(f1[(f1.org == c_org) & (f1.location == slug)][COL].iloc[0])
    l1 = pd.read_csv(R_ / f"local_s{c_s}_{c_org}" / f"{c_org}_local_per_district_mae.csv")
    l1 = float(l1[l1.district == slug][COL].iloc[0])
    k = (T.horizon == c_h) & (T.client == c_org) & (T.group == c_g); assert k.sum() == 1, a.cell
    CELL = (c_h, c_org, c_g, c_s, f1, l1, float(T.loc[k, "fl"].iloc[0]), float(T.loc[k, "local"].iloc[0]))
    T.loc[k, ["fl", "local", "gain"]] = [f1, l1, l1 - f1]
T.round(4).to_csv(f"{OUT}.csv", index=False)

Z = pd.read_csv(HERE.parent / "scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone")
GEO = {"Watthana": "Vadhana"}
B = gpd.read_file(a.boundaries).to_crs(epsg=3857)
B = B[B.shapeName.isin([GEO.get(n, n) for n in Z.name])].copy()
_c = B.geometry.centroid.to_crs(epsg=4326)
B = B[_c.x.between(100.3, 101.0).values & _c.y.between(13.45, 14.0).values].copy()
B["zone"] = B.shapeName.map({GEO.get(n, n): z for z, n in Z.name.items()})
assert len(B) == 50 and B.zone.notna().all()
B = B.set_index("zone"); B["group"] = Z.group
GB = B.dissolve(by="group")
GCOL = {"Central Bangkok": "#1f5fbf", "Northern Bangkok": "#7a3db8", "Eastern Bangkok": "#c2389e",
        "Southern Bangkok": "#e8710a", "Northern Thonburi": "#1aa5b8", "Southern Thonburi": "#c99a06"}
GB_IN = GB.geometry.buffer(-250)
from shapely.ops import polylabel
def _centre(geom):                    # visual centre: the point deepest inside the (largest part of the) group
    if geom.geom_type == "MultiPolygon":
        geom = max(geom.geoms, key=lambda g: g.area)
    return polylabel(geom, tolerance=50)
LABPT = GB.geometry.apply(_centre)
x0, y0, x1, y1 = B.total_bounds
px, py = (x1 - x0) * 0.03, (y1 - y0) * 0.03
GREENS = LinearSegmentedColormap.from_list("g", plt.get_cmap("Greens")(np.linspace(0.25, 1.0, 256)))
halo = [pe.withStroke(linewidth=2.5, foreground="white")]
OFF = {"Northern Thonburi": (-11000, 9000), "Central Bangkok": (6000, 12500), "Southern Bangkok": (14000, -9000)}   # metres

fig, axes = plt.subplots(2, 3, figsize=(17, 9.6) if not a.fs else (36, 23), facecolor="white")
if a.fs:                                           # big font: room for titles, legend, colour bars, footnote (set before the bars)
    fig.subplots_adjust(top=0.84, bottom=0.14, hspace=0.30, wspace=0.08)
for j, h in enumerate((1, 6, 24)):
    vmax = max(T[T.horizon == h].gain.max(), 1e-6)
    norm = Normalize(vmin=0, vmax=vmax)
    for i, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        ax = axes[i, j]
        d = T[(T.horizon == h) & (T.client == org)].set_index("group")
        g = GB.assign(gain=d.gain)
        up = g.gain > 0
        g[~up].plot(ax=ax, color="#d9d9d9", alpha=0.75, edgecolor="none", zorder=2)
        if up.any():
            g[up].plot(ax=ax, column="gain", cmap=GREENS, norm=norm, alpha=0.85, edgecolor="none", zorder=2)
        B.boundary.plot(ax=ax, color="#9a9a9a", linewidth=0.3, zorder=2.2)
        for grp, geom in GB_IN.items():
            gpd.GeoSeries([geom], crs=GB.crs).boundary.plot(ax=ax, color=GCOL[grp], linewidth=1.8, zorder=2.5)
        for grp, pt in LABPT.items():              # number only where FL improves (no +/- signs)
            if a.best_m or a.chosen:               # every group: FL MAE (+ its best m) (as the time series)
                dx, dy = (0, 0) if a.chosen else OFF.get(grp, (0, 0))   # chosen map: value inside its group, no line
                lab = (f"{d.fl[grp]:.2f}" if a.chosen else f"{a.metric.upper()} {d.fl[grp]:.2f}\nm = {int(d.m[grp])}")
                ax.annotate(lab, (pt.x, pt.y),
                            xytext=(pt.x + dx, pt.y + dy), ha="center", va="center", fontsize=F(8.5) if a.chosen else 9.5, fontweight="bold",
                            color="#1f1f1f", zorder=4, path_effects=halo,
                            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8) if (dx or dy) else None)
            elif a.values:                         # actual MSE of both methods, every group
                ax.annotate(f"{d.fl[grp]:.1f}" + ("†" if CELL and (h, org, grp) == CELL[:3] else ""), (pt.x, pt.y),
                            ha="center", va="center", fontsize=F(10),
                            fontweight="bold", color="#1f1f1f", zorder=4, path_effects=halo, linespacing=1.1)
            elif d.gain[grp] > 0:
                ax.annotate(f"{d.gain[grp]:.2f}", (pt.x, pt.y), ha="center", va="center", fontsize=F(10), fontweight="bold",
                            color="#1f1f1f", zorder=4, path_effects=halo)
        ax.set_xlim(x0 - px, x1 + px); ax.set_ylim(y0 - py, y1 + py)
        cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution=False)
        ax.set_axis_off()
        n_up = int(up.sum())
        fs = FLSEL[(h, org)].replace("FedProx ", "FedProx $\\mu$=")
        mt = f", m = {CHOSEN[(h, org)][0]}" if a.chosen else ""
        fs = "FedAvg" if FLSEL[(h, org)] == "FedAvg" else fs
        ax.set_title(f"{title}, {h}-hour horizon, {fs}{mt}\nFL improves {n_up} of 6 groups", fontsize=F(12), fontweight="bold")
        print(f"{title:6s} {h:>2d} h: FL improves {n_up}/6 groups; gain per group: "
              + ", ".join(f"{k.split()[0][:5]}{k.split()[1][:3]} {v:+.3f}" for k, v in d.gain.items()))
    sm = plt.cm.ScalarMappable(cmap=GREENS, norm=norm)
    cb = fig.colorbar(sm, ax=axes[:, j], orientation="horizontal", fraction=0.035, pad=0.03 if not a.fs else 0.02, aspect=30)
    cb.set_label((f"Local {a.metric.upper()} $-$ FedProx {a.metric.upper()} {UNIT} (colour)\nnumber = FedProx test {a.metric.upper()}; grey = Local better"
                  if a.values else f"Reduction in {a.metric.upper()} by FL {UNIT}" + "\n" + "darker green = larger improvement;  grey = no improvement"),
                 fontsize=F(10))
    cb.ax.tick_params(labelsize=F(10))
mtxt = "nearest group" if a.m == 1 else f"{a.m} nearest groups" if a.m < 6 else "all 6 groups"
flt = "best FL setting per panel" if a.mu == "best" else FL
if a.chosen:
    fig.suptitle(f"SC4 (group level): FL test {a.metric.upper()} {UNIT} per district group (value) at the "
                 + ("m and FL setting per panel from the group-win bar charts (most groups improved)" if FROM_BARS else
                    "chosen m and FL setting per panel") + ", colour = reduction vs Local, mean over 4 seeds",
                 fontweight="bold", fontsize=F(13), y=0.995)
elif a.best_m:
    fig.suptitle(f"SC4 (group level): FL test {a.metric.upper()} per district group at its best m (label), colour = reduction "
                 f"vs Local at that m, mean over 4 seeds", fontweight="bold", fontsize=F(13), y=0.995)
else:
    fig.suptitle(f"SC4 (group level): " + (f"test {a.metric.upper()} {UNIT} per zone group, {flt} (number), colour = Local minus FedProx, " if a.values else f"reduction in test {a.metric.upper()} by federation per district group, {flt} vs Local, ") +
                 ("\n" if a.fs else "") + f"m = {a.m} ({mtxt}), mean over 4 seeds" + (", except † = one seed" if CELL else ""), fontweight="bold", fontsize=F(13), y=0.995 if not a.fs else 1.0)
fig.legend(handles=[Line2D([], [], color=GCOL[g], lw=2.2, label=g) for g in
                    ("Central Bangkok", "Northern Bangkok", "Eastern Bangkok", "Southern Bangkok", "Northern Thonburi",
                     "Southern Thonburi")], loc="upper center", ncol=6 if not a.fs else 3, fontsize=F(10), frameon=False,
           bbox_to_anchor=(0.5, 0.965 if not a.fs else 0.95), title="Zone groups", title_fontsize=F(10))
if CELL:
    fig.text(0.5, 0.005 if not a.fs else 0.045, f"† {CELL[2].replace(' Bangkok', '')}, {CELL[1].upper()}, {CELL[0]}-hour horizon, m = {a.m}: seed {CELL[3]} only "
             f"(FedProx {CELL[4]:.2f}, Local {CELL[5]:.2f});" + ("\n" if a.fs else " ") + f"mean over 4 seeds: FedProx {CELL[6]:.2f}, Local {CELL[7]:.2f}. "
             "All other groups: mean over 4 seeds.", ha="center", va="top", fontsize=F(12), style="italic")
fig.savefig(f"{OUT}.png", dpi=250, bbox_inches="tight", facecolor="white")      # PNG only
print("saved ->", f"{OUT}.png/.csv")
