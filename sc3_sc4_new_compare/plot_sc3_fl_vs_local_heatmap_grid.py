"""SC3 heatmap grid: rows BMA / OpenAQ, columns 1 / 6 / 24 h. Cell = FedProx (mu=0.1) MSE (bold) with Local in
brackets; colour = relative MSE reduction vs Local (blue = FedProx better, red = Local better). 4-seed mean. No training.
    python3 -u sc3_sc4_new_compare/plot_sc3_fl_vs_local_heatmap_grid.py 2>&1 | tee sc3_sc4_new_compare/sc3_heatmap_fl_vs_local.log
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent.parent; FS = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix"})
G = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
SH = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv"); T = T[T.scenario == "SC3"]
T = T.pivot_table(index=["client", "horizon_h", "group", "m"], columns="method", values="test_mse")
fig, axes = plt.subplots(2, 3, figsize=(30, 18), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        ax = axes[i, j]
        fp = np.array([[T.loc[(org, H, g, m), "FedProx 0.1"] for m in range(6)] for g in G])
        lo = np.array([[T.loc[(org, H, g, m), "Local"] for m in range(6)] for g in G])
        pct = 100 * (lo - fp) / lo
        ax.imshow(pct, cmap="RdBu", vmin=-30, vmax=30, aspect="auto")
        for r in range(6):
            for c in range(6):
                col = "white" if abs(pct[r, c]) > 18 else "black"
                ax.text(c, r - 0.13, f"{fp[r, c]:.1f}", ha="center", va="center", fontsize=FS * 0.8, fontweight="bold", color=col)
                ax.text(c, r + 0.23, f"({lo[r, c]:.1f})", ha="center", va="center", fontsize=FS * 0.6, color=col)
        ax.set_xticks(range(6), [f"m={m}" for m in range(6)], fontsize=FS * 0.85)
        ax.set_yticks(range(6), SH if j == 0 else [""] * 6, fontsize=FS * 0.85)
        ax.set_title(f"{cl}, {H}-hour horizon", fontsize=FS, fontweight="bold")
        print(f"{cl:6s} {H:2d} h: FedProx better {int((pct > 0).sum())}/36")
sm = plt.cm.ScalarMappable(cmap="RdBu", norm=plt.Normalize(-30, 30))
cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.03, pad=0.07, aspect=50)
cb.set_label("MSE reduction by FedProx vs Local (%)  (blue = FedProx better, red = Local better)", fontsize=FS * 0.85)
cb.ax.tick_params(labelsize=FS * 0.8)
fig.text(0.5, 0.01, "SC3. Bold = FedProx ($\\mu$ = 0.1) test MSE, brackets = Local test MSE. Mean over 4 seeds.",
         ha="center", fontsize=FS * 0.8, style="italic")
OUT = P / "sc3_sc4_new_compare/sc3_heatmap_fl_vs_local.png"
fig.savefig(OUT, dpi=200, facecolor="white", bbox_inches="tight"); print("saved ->", OUT)
