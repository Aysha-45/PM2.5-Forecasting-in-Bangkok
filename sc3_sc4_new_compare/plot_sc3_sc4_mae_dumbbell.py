"""Slide: SC3 vs SC4 test MAE per zone group, FedProx (mu = 0.1), m = 1, 1 / 6 / 24 h, BMA and OpenAQ (dumbbell).
Full test period, values from thesis/table_sc3_sc4_all_m_per_group.csv. Plotting only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_sc4_mae_dumbbell.py 2>&1 | tee sc3_sc4_new_compare/plot_sc3_sc4_mae_dumbbell.log
-> sc3_sc4_new_compare/sc3_sc4_mae_dumbbell.png
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FS = 20
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
C3, C4, TIE = "#1F5FA8", "#E07B1F", "#999999"
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok",
          "Southern Thonburi"]
SHORT = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
         "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}

d = pd.read_csv("thesis/table_sc3_sc4_all_m_per_group.csv")
d = d[(d.m == 1) & (d.method == "FedProx 0.1")]
XMAX = float(d.test_mae[d.horizon_h.isin([1, 6, 24])].max()) * 1.05
fig, axes = plt.subplots(2, 3, figsize=(22, 11), facecolor="white")
for i, (cl, name) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        ax = axes[i, j]
        q = d[(d.client == cl) & (d.horizon_h == H)].pivot(index="group", columns="scenario", values="test_mae")
        q = q.loc[GROUPS[::-1]]
        n3 = n4 = 0
        for y, (g, r) in enumerate(q.iterrows()):
            a, b = r.SC3, r.SC4
            col = TIE if abs(a - b) < 0.005 else (C3 if a < b else C4)
            n3 += a < b - 0.005; n4 += b < a - 0.005
            ax.plot([a, b], [y, y], color=col, lw=3, zorder=1)
            ax.scatter(a, y, s=150, color=C3, edgecolor="white", lw=1.5, zorder=3)
            ax.scatter(b, y, s=150, marker="D", color=C4, edgecolor="white", lw=1.5, zorder=2)
            print(f"{name:6s} {H:2d} h  {SHORT[g]:12s} SC3 {a:5.2f}  SC4 {b:5.2f}  diff {b - a:+.2f}")
        ax.set_xlim(0, XMAX)   # same x-axis in every panel
        ax.set_yticks(range(len(q))); ax.set_yticklabels([SHORT[g] for g in q.index] if j == 0 else [])
        ax.tick_params(labelsize=FS - 2); ax.grid(axis="x", alpha=0.3)
        ax.set_title(f"{name}, {H} h  (SC3 lower {n3}/6, SC4 lower {n4}/6)", fontsize=FS, fontweight="bold")
        if i == 1:
            ax.set_xlabel("Test MAE ($\\mu$g/m$^3$)", fontsize=FS)
        print(f"{name:6s} {H:2d} h  SC3 lower {n3}/6, SC4 lower {n4}/6")
h = [Line2D([], [], marker="o", ls="", ms=13, color=C3, label="SC3 (most-correlated group)"),
     Line2D([], [], marker="D", ls="", ms=12, color=C4, label="SC4 (nearest group)"),
     Line2D([], [], color=C3, lw=3, label="SC3 lower"), Line2D([], [], color=C4, lw=3, label="SC4 lower"),
     Line2D([], [], color=TIE, lw=3, label="equal")]
fig.legend(handles=h, loc="lower center", ncol=5, fontsize=FS - 2, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.suptitle("SC3 vs SC4 test MAE per zone group, FedProx ($\\mu$ = 0.1), m = 1", fontsize=FS + 2, fontweight="bold")
fig.tight_layout(rect=(0, 0.05, 1, 0.96), w_pad=2)
OUT = Path("sc3_sc4_new_compare/sc3_sc4_mae_dumbbell.png")
fig.savefig(OUT, dpi=200, facecolor="white")   # PNG only
print("saved ->", OUT)
