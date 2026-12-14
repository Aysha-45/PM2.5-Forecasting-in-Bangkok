"""SC2: each dot = one zone; x = Local test MSE of the zone (how
difficult it is to forecast), y = relative MSE reduction of FedProx (mu = 0.1) vs Local (%); above 0 = FedProx better.
Rows BMA / OpenAQ, columns 1 / 6 / 24 h. Spearman rho in each title. Data: sc2_zone_win_map_mu0.1_circles.csv
(zone MSE = mean over 4 seeds). No training.

    cd <project> && python3 -u scenario-2/plot_sc2_gain_vs_local_scatter.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_gain_vs_local_scatter.log
-> scenario-2/sc2_fixed_test/plots/sc2_gain_vs_local_scatter.png
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = Path("scenario-2/sc2_fixed_test/plots")
FS = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
T = pd.read_csv(F / "sc2_zone_win_map_mu0.1_circles.csv")
fig, axes = plt.subplots(2, 3, figsize=(27, 14), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        d = T[(T.client == org) & (T.horizon_h == H)]
        ax = axes[i, j]; up = d.pct > 0
        ax.axhline(0, color="black", lw=1.3, zorder=1)
        ax.scatter(d.local_mse[~up], d.pct.clip(lower=-60)[~up], s=110, color="#a6a6a6", edgecolor="#555555", zorder=2,
                   label="Local better")
        ax.scatter(d.local_mse[up], d.pct[up], s=110, color="#2E9E4F", edgecolor="#1a1a1a", zorder=3, label="FedProx better")
        r = spearmanr(d.local_mse, d.pct)
        ax.set_title(f"{cl}, {H}-hour horizon: FedProx better in {int(up.sum())}/50",   # no Spearman
                     fontsize=FS, fontweight="bold")
        ax.set_ylim(-62, max(45, float(d.pct.max()) * 1.15))
        ax.tick_params(labelsize=FS); ax.grid(alpha=0.3, zorder=0)
        if i == 1:
            ax.set_xlabel(r"Local test MSE of the zone ($\mu$g/m$^3$)$^2$", fontsize=FS)
        if j == 0:
            ax.set_ylabel("MSE reduction by FedProx (%)", fontsize=FS)
        print(f"{cl:6s} {H:2d} h: better {int(up.sum())}/50, rho {r.correlation:.2f} p {r.pvalue:.3g}, clipped {int((d.pct < -60).sum())}")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, prop={"size": FS, "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, "Each dot = one zone (mean over 4 seeds). FedProx ($\\mu$ = 0.1).",
         ha="center", fontsize=FS, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 0.94), h_pad=2.0, w_pad=1.5)
OUT = F / "sc2_gain_vs_local_scatter_fs25.png"
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
