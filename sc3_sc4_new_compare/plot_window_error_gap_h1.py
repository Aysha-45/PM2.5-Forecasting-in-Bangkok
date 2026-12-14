"""Hourly error gap FedProx vs Local, 1 h, m = 1, 14-18 Jan 2026.
Bar per hour = |Local - observed| - |FedProx - observed| (ug/m3): blue (> 0) = FedProx closer, red (< 0) = Local closer.
Rows = 6 district groups, columns = SC3 / SC4. Same y-axis in a row. Title: window MAE of both methods.
Data: window_fl_vs_local_h1_{SC3,SC4}_{client}_m1_0114-0118.csv (plot_window_fl_vs_local_h1.py). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_window_error_gap_h1.py 2>&1 | tee sc3_sc4_new_compare/window_error_gap_h1_bma_m1_0114-0118.log
-> sc3_sc4_new_compare/window_error_gap_h1_{client}_m1_0114-0118.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent
_p = argparse.ArgumentParser(); _p.add_argument("--client", default="bma", choices=("bma", "openaq"))
_p.add_argument("--tag", default="m1_0114-0118")
a = _p.parse_args()
TITLE = {"bma": "BMA", "openaq": "OpenAQ"}[a.client]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = {sc: pd.read_csv(P / f"window_fl_vs_local_h1_{sc}_{a.client}_{a.tag}.csv", parse_dates=["time"]) for sc in ("SC3", "SC4")}
GROUPS = list(D["SC3"].group.unique())
BLUE, RED = "#2E75B6", "#D93025"
fig, axes = plt.subplots(len(GROUPS), 2, figsize=(20, 22), facecolor="white", sharex=True)
for i, g in enumerate(GROUPS):
    lim = 0
    for sc in ("SC3", "SC4"):
        d = D[sc][D[sc].group == g]
        lim = max(lim, float(((d.local - d.observed).abs() - (d.fedprox - d.observed).abs()).abs().max()))
    for j, sc in enumerate(("SC3", "SC4")):
        d = D[sc][D[sc].group == g].dropna(subset=["observed"])
        gap = (d.local - d.observed).abs() - (d.fedprox - d.observed).abs()
        mf, ml = (d.fedprox - d.observed).abs().mean(), (d.local - d.observed).abs().mean()
        ax = axes[i, j]
        ax.bar(d.time, gap, width=1 / 24 * 0.85, color=np.where(gap > 0, BLUE, RED), zorder=2)
        ax.axhline(0, color="black", lw=1)
        ax.set_ylim(-lim * 1.1, lim * 1.1); ax.grid(axis="y", alpha=0.25); ax.tick_params(labelsize=13)
        n = int((gap > 0).sum())
        part = "correlated group" if sc == "SC3" else "nearest group"
        ax.set_title(f"{sc} ({part}), {g}: MAE FedProx {mf:.2f}, Local {ml:.2f}; FedProx closer in {n}/{len(gap)} h",
                     fontsize=14, fontweight="bold")
        if j == 0:
            ax.set_ylabel("Local error −\nFedProx error", fontsize=13)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        print(f"{sc} {g:18s}: MAE FedProx {mf:.3f} Local {ml:.3f}; FedProx closer {n}/{len(gap)} h; mean gap {gap.mean():+.3f}")
fig.legend(handles=[Patch(color=BLUE, label="FedProx closer to observed"), Patch(color=RED, label="Local closer to observed")],
           loc="upper center", ncol=2, fontsize=16, frameon=False, bbox_to_anchor=(0.5, 0.985))
fig.suptitle(f"{TITLE}, 1-hour horizon, m = 1, 14–18 Jan 2026: hourly |Local error| − |FedProx error| ($\\mu$g/m$^3$), "
             "FedProx $\\mu$ = 0.1, forecast = mean over 4 seeds", fontsize=17, fontweight="bold", y=0.998)
fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.2)
OUT = P / f"window_error_gap_h1_{a.client}_{a.tag}.png"
fig.savefig(OUT, dpi=180, facecolor="white")      # PNG only
print("saved ->", OUT)
