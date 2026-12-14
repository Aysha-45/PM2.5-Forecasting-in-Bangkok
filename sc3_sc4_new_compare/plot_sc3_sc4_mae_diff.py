"""Slide: SC3 vs SC4 MAE difference per zone group, FedProx (mu = 0.1), m = 1, 1 / 6 / 24 h, BMA and OpenAQ.
Bar = (SC4 MAE - SC3 MAE) / SC3 MAE * 100. Right of 0 = SC3 lower error, left = SC4 lower. Same x-axis in both panels.
Full test period, values from thesis/table_sc3_sc4_all_m_per_group.csv. Plotting only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_sc4_mae_diff.py 2>&1 | tee sc3_sc4_new_compare/plot_sc3_sc4_mae_diff.log
-> sc3_sc4_new_compare/sc3_sc4_mae_diff.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 22
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok",
          "Southern Thonburi"]
SHORT = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
         "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}
HCOL = {1: "#1F5FA8", 6: "#E377C2", 24: "#F28E2B"}   # blue, pink, orange

d = pd.read_csv("thesis/table_sc3_sc4_all_m_per_group.csv")
d = d[(d.m == 1) & (d.method == "FedProx 0.1")]
p = d.pivot_table(index=["client", "horizon_h", "group"], columns="scenario", values="test_mae")
p["diff"] = (p.SC4 - p.SC3) / p.SC3 * 100
lim = float(np.ceil(p["diff"].abs().max() / 2) * 2) + 2

fig, axes = plt.subplots(1, 2, figsize=(22, 9.5), facecolor="white", sharex=True)
W = 0.26
for ax, (cl, name) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
    y0 = np.arange(len(GROUPS))[::-1]
    for k, H in enumerate((1, 6, 24)):
        v = [p.loc[(cl, H, g), "diff"] for g in GROUPS]
        ax.barh(y0 + (1 - k) * W, v, height=W * 0.9, color=HCOL[H], label=f"{H} h", zorder=2)
        for g, x in zip(GROUPS, v):
            print(f"{name:6s} {H:2d} h  {SHORT[g]:12s} SC3 {p.loc[(cl, H, g), 'SC3']:5.2f}  "
                  f"SC4 {p.loc[(cl, H, g), 'SC4']:5.2f}  diff {x:+6.1f} %")
    ax.axvline(0, color="black", lw=1.5, zorder=3)
    ax.set_yticks(y0); ax.set_yticklabels([SHORT[g] for g in GROUPS] if cl == "bma" else [])
    ax.set_xlim(-lim, lim)
    ax.set_title(name, fontsize=FS + 2, fontweight="bold")
    ax.set_xlabel("MAE difference, SC4 vs SC3 (%)", fontsize=FS)
    ax.tick_params(labelsize=FS - 2); ax.grid(axis="x", alpha=0.3, zorder=0)
    ax.text(0.98, 1.01, "SC3 lower error →", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS - 3,
            color="#1F5FA8", fontweight="bold")
    ax.text(0.02, 1.01, "← SC4 lower error", transform=ax.transAxes, ha="left", va="bottom", fontsize=FS - 3,
            color="#C55A11", fontweight="bold")
hh, ll = axes[0].get_legend_handles_labels()
fig.legend(hh, ll, title="Horizon", fontsize=FS - 2, title_fontsize=FS - 2, frameon=False, ncol=3,
           loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("SC3 vs SC4 test MAE per zone group, FedProx ($\\mu$ = 0.1), m = 1", fontsize=FS + 2,
             fontweight="bold")
fig.tight_layout(rect=(0, 0.1, 1, 0.95), w_pad=3)
OUT = Path("sc3_sc4_new_compare/sc3_sc4_mae_diff.png")
fig.savefig(OUT, dpi=200, facecolor="white")   # PNG only
print("x-limit ±", lim, "%\nsaved ->", OUT)
