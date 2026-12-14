"""SC2 main result in the same style as scenario-1/plot_sc1_main_bars.py: per panel Centralized, Local, FedProx
mu = 0.1 (selected at 1 h by lowest FL MSE, kept fixed for 6 h and 24 h). Mean zone test MSE over 50 zones and 4 seeds.
Values from scenario-2/sc2_fixed_test/plots/sc2_mse_grid_horizons.csv (made by plot_sc2_mse_grid_horizons.py); 24 h
Centralized is read from sc2_fixed_test/horizons/h24/central_s*_{org}/ when the run is complete, else marked 'run pending'.
All text size 25, Times New Roman. No training.

    cd <project> && python3 -u scenario-2/plot_sc2_main_bars.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_main_bars_mu0.1.log
-> scenario-2/sc2_fixed_test/plots/sc2_main_bars_mu0.1.png
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_p = argparse.ArgumentParser()
_p.add_argument("--ytop", default="1=60,6=135,24=180", help="y-axis top per horizon")
a = _p.parse_args()
YTOP = {int(k): float(v) for k, v in (x.split("=") for x in a.ytop.split(","))}
F = Path("scenario-2/sc2_fixed_test")
FL = ("FedProx mu=0.1", "FedProx\n($\\mu$ = 0.1)")
COL = {"Centralized": "#D93025", "Local": "#a6a6a6", "FL": "#2E75B6"}
FS = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
T = pd.read_csv(F / "plots/sc2_mse_grid_horizons.csv")
fig, axes = plt.subplots(2, 3, figsize=(21, 13), facecolor="white")
for j, H in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        t = T[(T.horizon_h == H) & (T.client == title)].set_index("method").mse
        cen = t.get("Centralized")
        cf = [F / "horizons" / f"h{H}" / f"central_s{s}_{org}" / f"{org}_local_per_district_mae.csv" for s in (7, 42, 123, 2024)]
        if cen is None and all(c.exists() for c in cf):
            v = [pd.read_csv(c).test_mse for c in cf]
            if all(len(z) == 50 for z in v):
                cen = float(sum(z.mean() for z in v) / 4)
        vals = {"Centralized": cen, "Local": t["Local"], "FL": t[FL[0]]}
        ax = axes[i, j]; top = YTOP[H]
        for k, (name, v) in enumerate(vals.items()):
            if v is None:
                ax.text(k, top * 0.04, "run\npending", ha="center", va="bottom", fontsize=FS * 0.8, color=COL[name], style="italic")
                continue
            ax.bar(k, v, 0.6, color=COL[name], edgecolor="white", zorder=2)
            ax.text(k, v + top * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=FS, clip_on=False, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.set_xticks(range(3), ["Centralized", "Local", FL[1]], fontsize=FS)
        ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=FS, fontweight="bold", pad=20)
        if j == 0:
            ax.set_ylabel(r"Mean zone test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
        print(f"{title:6s} {H:2d} h: " + " | ".join(f"{k} {'pending' if v is None else f'{v:.3f}'}" for k, v in vals.items()))
fig.text(0.5, 0.005, "FedProx (μ = 0.1), selected at 1 h and kept fixed for 6 h and 24 h. Mean over 4 seeds and 50 zones.",
         ha="center", fontsize=FS, style="italic")
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6, w_pad=1.4)
OUT = F / "plots" / "sc2_main_bars_mu0.1.png"
fig.savefig(OUT, dpi=300, facecolor="white")          # PNG only
print("saved ->", OUT)
