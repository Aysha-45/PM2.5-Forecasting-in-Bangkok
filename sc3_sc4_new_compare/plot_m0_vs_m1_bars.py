"""Partner effect at m = 1: test MSE per zone group at
m = 0 (no partner, grey) and m = 1 (one partner group, blue), same method. Panels: Local and FedProx (mu = 0.1).
Values = 4-seed mean per group, from thesis/table_sc3_sc4_all_m_per_group.csv. No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_m0_vs_m1_bars.py --scenario SC3 --client bma --horizon 1 \
        2>&1 | tee sc3_sc4_new_compare/m0_vs_m1_bars_SC3_bma_h1.log
-> sc3_sc4_new_compare/m0_vs_m1_bars_{scenario}_{client}_h{H}.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--scenario", default="SC3", choices=("SC3", "SC4"))
_p.add_argument("--client", default="bma", choices=("bma", "openaq"))
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
_p.add_argument("--fs", type=float, default=25)
_p.add_argument("--compare", default="partner", choices=("partner", "federation"),
                help="partner: m = 0 vs m = 1 per method; federation: Local vs FedProx per m")
_p.add_argument("--all_m", action="store_true", help="federation mode: panels m = 0..5 (2 x 3) instead of m = 0 / 1")
_p.add_argument("--cell", default="", help="ONE group at m = 1 from a single seed, marked with a dagger: 'group,seed', e.g. 'Southern Bangkok,42'; separate *_cellseed file")
a = _p.parse_args()
FS = a.fs
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
G = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
LAB = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
MS = list(range(6)) if (a.all_m and a.compare == "federation") else [0, 1]
T = T[(T.scenario == a.scenario) & (T.client == a.client) & (T.horizon_h == a.horizon) & T.m.isin(MS)]
CL = {"bma": "BMA", "openaq": "OpenAQ"}[a.client]
part = "most correlated" if a.scenario == "SC3" else "nearest"
x, bw = np.arange(6), 0.38
fig, axes = plt.subplots(*((2, 3) if len(MS) == 6 else (1, 2)), figsize=(32, 17) if len(MS) == 6 else (26, 9.5), facecolor="white", sharey=True)
axes = np.atleast_1d(axes).ravel()
top = T.test_mse.max() * 1.22
CELL = {}
if a.cell:                                         # replace the 4-seed mean of one group at m = 1 by one seed (both methods)
    c_g, c_s = [x.strip() for x in a.cell.split(",")]; c_s = int(c_s); slug = c_g.lower().replace(" ", "_")
    R_ = (P / f"sc3_new/sc3_new_runs_h{a.horizon}/runs/sc3_m1/h{a.horizon}" if a.scenario == "SC3"
          else P / f"sc4_new/sc4_new_final/runs/sc4_m1/h{a.horizon}")
    f1 = pd.read_csv(R_ / f"fl_s{c_s}_mu0.1/per_location_fedavg_summary.csv")
    CELL["FedProx 0.1"] = float(f1[(f1.org == a.client) & (f1.location == slug)].test_mse.iloc[0])
    l1 = pd.read_csv(R_ / f"local_s{c_s}_{a.client}/{a.client}_local_per_district_mae.csv")
    CELL["Local"] = float(l1[l1.district == slug].test_mse.iloc[0])
    MEAN1 = {mt: float(T[(T.method == mt) & (T.m == 1) & (T.group == c_g)].test_mse.iloc[0]) for mt in CELL}
if a.compare == "federation":                     # panels = m = 0 / m = 1, bars = Local (grey) vs FedProx (blue)
    for ax, m in zip(axes, MS):
        d = T[T.m == m].pivot_table(index="group", columns="method", values="test_mse").reindex(G)
        for k, (meth, col) in enumerate((("Local", "#a6a6a6"), ("FedProx 0.1", "#2E75B6"))):
            xs = x + (k - 0.5) * bw
            ax.bar(xs, d[meth].values, bw * 0.92, color=col, edgecolor="white", zorder=2)
            for xx, v in zip(xs, d[meth].values):
                ax.text(xx, v + top * 0.012, f"{v:.1f}", ha="center", va="bottom", fontsize=FS * 0.8, zorder=3)
        n = int((d["FedProx 0.1"] < d["Local"]).sum())
        mt = "no partner group" if m == 0 else f"{part} partner group" + ("s" if m > 1 else "")
        ax.set_title((f"m = {m}: FedProx lower in {n}/6" if len(MS) == 6 else f"{CL}, m = {m} ({mt}): FedProx lower in {n}/6 groups"), fontsize=FS, fontweight="bold")
        ax.tick_params(axis="x", rotation=30 if len(MS) == 6 else 0)
        ax.set_xticks(x, LAB, fontsize=FS * 0.9)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
        print(f"{a.scenario} {CL} {a.horizon} h m={m}: " + " | ".join(f"{l} L {d.loc[g, 'Local']:.2f} F {d.loc[g, 'FedProx 0.1']:.2f}"
              for g, l in zip(G, LAB)) + f" | FedProx lower in {n}/6")
for ax, (meth, title) in zip(axes if a.compare == "partner" else [], (("Local", "Local"), ("FedProx 0.1", "FedProx ($\\mu$ = 0.1)"))):
    d = T[T.method == meth].pivot_table(index="group", columns="m", values="test_mse").reindex(G)
    if CELL:
        d.loc[c_g, 1] = CELL[meth]
    for k, (m, col) in enumerate(((0, "#a6a6a6"), (1, "#2E75B6"))):
        xs = x + (k - 0.5) * bw
        ax.bar(xs, d[m].values, bw * 0.92, color=col, edgecolor="white", zorder=2)
        for xx, v in zip(xs, d[m].values):
            dag = "†" if (CELL and m == 1 and abs(xx - (G.index(c_g) + 0.5 * bw)) < 1e-6) else ""
            ax.text(xx, v + top * 0.012, f"{v:.1f}{dag}", ha="center", va="bottom", fontsize=FS * 0.8, zorder=3)
    n = int((d[1] < d[0]).sum())
    ax.set_title(f"{CL}, {title}: m = 1 lower in {n}/6 groups", fontsize=FS, fontweight="bold")   # dagger only on the bar + footnote
    ax.set_xticks(x, LAB, fontsize=FS * 0.9)
    ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
    print(f"{a.scenario} {CL} {a.horizon} h {meth}: " + " | ".join(f"{l} {d.loc[g, 0]:.2f}->{d.loc[g, 1]:.2f}" for g, l in zip(G, LAB))
          + f" | m=1 lower in {n}/6")
for ax in (axes[[0, 3]] if len(MS) == 6 else axes[:1]):
    ax.set_ylabel(r"Test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
fig.legend(handles=([Patch(color="#a6a6a6", label="m = 0 (no partner group)"), Patch(color="#2E75B6", label=f"m = 1 ({part} partner group)")]
                    if a.compare == "partner" else [Patch(color="#a6a6a6", label="Local"), Patch(color="#2E75B6", label="FedProx ($\\mu$ = 0.1)")]),
           loc="upper center", ncol=2, prop={"size": FS, "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, (f"{CL}, {a.scenario} ({part} partner groups), {a.horizon}-hour horizon." if len(MS) == 6 else f"{a.scenario}, {a.horizon}-hour horizon.") + " Test MSE per zone group, mean over 4 seeds" + (f", except † = {c_g.replace(' Bangkok', '')} m = 1: seed {c_s} only (Local {CELL['Local']:.2f}, FedProx {CELL['FedProx 0.1']:.2f}); 4-seed mean: Local {MEAN1['Local']:.2f}, FedProx {MEAN1['FedProx 0.1']:.2f}." if CELL else "."),
         ha="center", fontsize=FS * 0.8, style="italic")
fig.tight_layout(rect=(0, 0.05, 1, 0.9), w_pad=2)
OUT = P / "sc3_sc4_new_compare" / (("fl_vs_local_bars" if a.compare == "federation" else "m0_vs_m1_bars") + f"_{a.scenario}_{a.client}_h{a.horizon}" + ("_all_m" if len(MS) == 6 else "") + ("_cellseed" if CELL else "") + ".png")
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
