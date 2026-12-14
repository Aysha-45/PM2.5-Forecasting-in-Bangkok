"""Partner-effect heatmap per zone group. Cell = % change of the group's test MSE at m
compared with m = 0 (no partner), same method (default FedProx mu = 0.1); rows = 6 zone groups, columns = m = 1..5.
Blue = lower error than m = 0 (partner helps), red = higher. Panels: BMA / OpenAQ (rows) x SC3 / SC4 (columns).
Data: thesis/table_sc3_sc4_all_m_per_group.csv (4-seed mean per group). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_partner_change_heatmap.py --horizon 1 2>&1 | tee sc3_sc4_new_compare/partner_change_heatmap_h1_FedProx.log
-> sc3_sc4_new_compare/partner_change_heatmap_h{H}_{method}.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
_p.add_argument("--method", default="FedProx", choices=("FedProx", "Local"))
_p.add_argument("--fs", type=float, default=22)
a = _p.parse_args()
FS, H = a.fs, a.horizon
METH = "FedProx 0.1" if a.method == "FedProx" else "Local"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
G = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
LAB = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
T = T[(T.horizon_h == H) & (T.method == METH)]
CMAP = LinearSegmentedColormap.from_list("br", ["#2166ac", "#92c5de", "#f7f7f7", "#f4a582", "#b2182b"])
fig, axes = plt.subplots(2, 2, figsize=(22, 15), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    V = {}
    for sc in ("SC3", "SC4"):
        d = T[(T.client == org) & (T.scenario == sc)].pivot_table(index="group", columns="m", values="test_mse").reindex(G)
        V[sc] = (100 * (d[list(range(1, 6))].values - d[[0]].values) / d[[0]].values)
    lim = max(5.0, float(np.ceil(max(np.abs(v).max() for v in V.values()) / 5) * 5))
    norm = TwoSlopeNorm(0, -lim, lim)
    for j, sc in enumerate(("SC3", "SC4")):
        ax, v = axes[i, j], V[sc]
        im = ax.imshow(v, cmap=CMAP, norm=norm, aspect="auto")
        for r in range(6):
            for c in range(5):
                ax.text(c, r, f"{v[r, c]:+.1f}", ha="center", va="center", fontsize=FS * 0.85, fontweight="bold",
                        color="white" if abs(v[r, c]) > 0.6 * lim else "black")
        n1 = int((v[:, 0] < 0).sum())
        part = "most correlated" if sc == "SC3" else "nearest"
        ax.set_title(f"{cl}, {sc} ({part} groups): m = 1 lower in {n1}/6", fontsize=FS, fontweight="bold")
        ax.set_xticks(range(5), [f"m={m}" for m in range(1, 6)], fontsize=FS)
        ax.set_yticks(range(6), LAB, fontsize=FS)
        for y in np.arange(0.5, 5.5):
            ax.axhline(y, color="white", lw=1)
        for x in np.arange(0.5, 4.5):
            ax.axvline(x, color="white", lw=1)
        print(f"{cl:6s} {H:2d} h {sc} {a.method}: " + " | ".join(f"{l} " + " ".join(f"{x:+.1f}" for x in v[k]) for k, l in enumerate(LAB)))
    cb = fig.colorbar(im, ax=axes[i, :], fraction=0.025, pad=0.02)
    cb.set_label("MSE change vs m = 0 (%)\n(blue = partner lowers error)", fontsize=FS * 0.85)
    cb.ax.tick_params(labelsize=FS * 0.8)
meth = "FedProx ($\\mu$ = 0.1)" if a.method == "FedProx" else "Local"
fig.suptitle(f"{H}-hour horizon, {meth}: change in test MSE per zone group when m partner groups are added, compared with m = 0",
             fontsize=FS * 1.05, fontweight="bold", y=0.99)
fig.text(0.45, 0.01, "Cell = (MSE at m − MSE at m = 0) / MSE at m = 0 × 100, same zone group and method; mean over 4 seeds.",
         ha="center", fontsize=FS * 0.8, style="italic")
fig.subplots_adjust(left=0.1, right=0.86, top=0.92, bottom=0.07, hspace=0.25, wspace=0.25)
OUT = P / "sc3_sc4_new_compare" / f"partner_change_heatmap_h{H}_{a.method}.png"
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
