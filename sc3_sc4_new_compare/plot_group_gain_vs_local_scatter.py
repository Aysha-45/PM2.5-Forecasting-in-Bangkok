"""SC3 / SC4 version of the SC2 scatter: each dot = one zone group at m = 1; x = Local test MSE of the group,
y = relative MSE reduction of FedProx (mu = 0.1) vs Local (%); above 0 = FedProx better. Circles = SC3 (most correlated
partner), squares = SC4 (nearest partner); green = FedProx better, grey = Local better; group name next to each dot.
Rows BMA / OpenAQ, columns 1 / 6 / 24 h. Data: thesis/table_sc3_sc4_all_m_per_group.csv (4-seed mean). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_group_gain_vs_local_scatter.py 2>&1 | tee sc3_sc4_new_compare/group_gain_vs_local_scatter_m1.log
-> sc3_sc4_new_compare/group_gain_vs_local_scatter_m1.png
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import argparse
_p = argparse.ArgumentParser(); _p.add_argument("--all_m", action="store_true", help="all m = 0..5 (36 dots per panel), m written in each dot")
A = _p.parse_args()

P = Path(__file__).resolve().parent.parent
FS = 22
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
SH = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
      "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
T = T[T.m.isin(range(6) if A.all_m else [1])].pivot_table(index=["scenario", "client", "horizon_h", "group", "m"], columns="method", values="test_mse").reset_index()
T["pct"] = 100 * (T["Local"] - T["FedProx 0.1"]) / T["Local"]
fig, axes = plt.subplots(2, 3, figsize=(27, 14), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        ax = axes[i, j]; ax.axhline(0, color="black", lw=1.3, zorder=1)
        d = T[(T.client == org) & (T.horizon_h == H)]
        for sc, mk in (("SC3", "o"),):   # SC3 only
            e = d[d.scenario == sc]
            ax.scatter(e.Local, e.pct, s=320 if A.all_m else 220, marker=mk, c=["#2E9E4F" if v > 0 else "#a6a6a6" for v in e.pct],
                       edgecolor="#1a1a1a", zorder=3)
        for g, mm, x, y in d[d.scenario == "SC3"][["group", "m", "Local", "pct"]].itertuples(index=False):
            if A.all_m:
                ax.annotate(str(mm), (x, y), ha="center", va="center", fontsize=FS * 0.5, color="white", fontweight="bold", zorder=4)
            else:
                ax.annotate(SH[g], (x, y), xytext=(8, 8), textcoords="offset points", fontsize=FS * 0.7)
        n3 = int((d[d.scenario == "SC3"].pct > 0).sum()); n4 = 0
        ax.set_title((f"{cl}, {H}-hour horizon: FedProx better in {n3}/36" if A.all_m else f"{cl}, {H}-hour horizon: FedProx better in {n3}/6 groups"), fontsize=FS * 0.9, fontweight="bold")
        lim = max(10, float(d[d.scenario == "SC3"].pct.abs().max()) * 1.3); ax.set_ylim(-lim, lim)
        ax.tick_params(labelsize=FS * 0.85); ax.grid(alpha=0.3, zorder=0)
        if i == 1:
            ax.set_xlabel(r"Local test MSE of the zone group ($\mu$g/m$^3$)$^2$", fontsize=FS * 0.9)
        if j == 0:
            ax.set_ylabel("MSE reduction by FedProx (%)", fontsize=FS * 0.9)
        print(f"{cl:6s} {H:2d} h: SC3 {n3}/6, SC4 {n4}/6")
h = [Line2D([], [], marker="o", ls="", ms=14, mfc="#2E9E4F", mec="black", label="FedProx better"),
     Line2D([], [], marker="o", ls="", ms=14, mfc="#a6a6a6", mec="black", label="Local better")]
fig.legend(handles=h, loc="upper center", ncol=2, prop={"size": FS * 0.9, "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, ("SC3, m = 0-5 (number in each dot = m)." if A.all_m else "SC3, m = 1 (most correlated partner group).") + " Each dot = one zone group (mean over 4 seeds). FedProx ($\\mu$ = 0.1).",
         ha="center", fontsize=FS * 0.8, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 0.94), h_pad=2.0, w_pad=1.5)
OUT = P / "sc3_sc4_new_compare" / ("group_gain_vs_local_scatter_SC3_all_m.png" if A.all_m else "group_gain_vs_local_scatter_SC3_m1.png")
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
