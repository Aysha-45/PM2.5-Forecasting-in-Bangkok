"""Per-m version of the reduction bars.
Panels: BMA / OpenAQ (rows) x SC3 (correlated groups) / SC4 (neighbour groups) (columns). Inside each district group,
6 thin bars = m = 0..5 (left to right, labelled under the bars); height = (Local MSE - FedProx MSE) / Local MSE x 100;
blue = FedProx lower, red = Local lower; value written on each bar. Same y-axis within a client.
Data: heatmap_{H}h_fl_vs_local_mu0.1_mse.csv (4-seed mean MSE per group and m). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_reduction_bars_per_m.py 2>&1 | tee sc3_sc4_new_compare/reduction_bars_per_m_24h_mu0.1_mse.log
-> sc3_sc4_new_compare/reduction_bars_per_m_{H}h_mu0.1_mse.png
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
_p.add_argument("--horizon", type=int, default=24, choices=(1, 6, 24))
_p.add_argument("--fs", type=float, default=22)
a = _p.parse_args()
H, FS = a.horizon, a.fs
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
LAB = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / f"sc3_sc4_new_compare/heatmap_{H}h_fl_vs_local_mu0.1_mse.csv")
D["pct"] = 100 * (D.local_mse - D.fedprox_mse) / D.local_mse
BLUE, RED = "#2E75B6", "#D93025"
gw, bw = 0.84, 0.84 / 6                       # group width, bar width
fig, axes = plt.subplots(2, 2, figsize=(26, 15), facecolor="white")
for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    d0 = D[D.client == org]
    lo = min(-3.0, float(np.floor(d0.pct.min() / 5) * 5)) - 3.5
    hi = float(np.ceil(d0.pct.max() / 5) * 5) + 5
    for j, sc in enumerate(("SC3", "SC4")):
        ax = axes[i, j]; ax.axhline(0, color="black", lw=1.2, zorder=1)
        d = d0[d0.scenario == sc]
        for gi, g in enumerate(GROUPS):
            s = d[d.group == g].set_index("m").pct.reindex(range(6))
            xs = gi - gw / 2 + bw / 2 + bw * np.arange(6)
            ax.bar(xs, s.values, bw * 0.9, color=[BLUE if v > 0 else RED for v in s.values], edgecolor="white",
                   linewidth=0.4, zorder=2)
            for xx, m, v in zip(xs, range(6), s.values):
                ax.text(xx, v + (hi - lo) * (0.012 if v >= 0 else -0.012), f"{v:.1f}", rotation=90, ha="center",
                        va="bottom" if v >= 0 else "top", fontsize=FS * 0.5, zorder=3)
                ax.text(xx, lo + (hi - lo) * 0.015, str(m), ha="center", va="bottom", fontsize=FS * 0.55, color="#555555")
            if gi:
                ax.axvline(gi - 0.5, color="#dddddd", lw=1, zorder=0)
        n = int((d.pct > 0).sum())
        ax.set_xticks(range(6), LAB, fontsize=FS * 0.85); ax.set_xlim(-0.5, 5.5)
        ax.set_ylim(lo, hi); ax.tick_params(axis="y", labelsize=FS * 0.85); ax.grid(axis="y", alpha=0.25, zorder=0)
        part = "correlated groups" if sc == "SC3" else "neighbour groups"
        ax.set_title(f"{title}, {sc} ({part})", fontsize=FS, fontweight="bold")
        if j == 0:
            ax.set_ylabel("Lower MSE with FedProx than Local (%)", fontsize=FS * 0.9)
        print(f"{title:6s} {sc}: FedProx lower in {n}/36; red (Local lower): " +
              ", ".join(f"{LAB[GROUPS.index(r.group)]} m{r.m} {r.pct:+.1f}%" for r in d[d.pct <= 0].itertuples()))
fig.legend(handles=[Patch(color=BLUE, label="FedProx lower MSE"), Patch(color=RED, label="Local lower MSE")],
           loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, f"{H}-hour horizon, FedProx μ = 0.1. In each group, 6 bars = m = 0, 1, 2, 3, 4, 5 (number under each bar). "
         "Bar = (Local MSE − FedProx MSE) / Local MSE × 100; group MSE = mean over 4 seeds.",
         ha="center", fontsize=FS * 0.75, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 0.95), h_pad=2.0, w_pad=1.5)
OUT = P / "sc3_sc4_new_compare" / f"reduction_bars_per_m_{H}h_mu0.1_mse.png"
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
