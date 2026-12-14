"""SC1 main result, 3 bars per panel: Centralized, Local, FL with the setting fixed from the 1 h
tuning (FedAvg for SC1), Centralized. Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h; y-axis fitted per panel so close
values stay visible; every bar carries its value. City-wide test MSE, fixed test data, mean over 4 seeds.
Data: sc1_fixed_test/eval_per_seed.csv, eval_h6_per_seed.csv, eval_h24_per_seed.csv (new_mse) and
sc1_fixed_test/central_h32_b32_d0.1_lr0.001_h{6,24}/s*/summary.csv (6 h / 24 h Centralized). No training.

    cd <project> && python3 -u scenario-1/plot_sc1_main_bars.py 2>&1 | tee scenario-1/plots_paper/sc1_main_bars_fedavg.log
-> scenario-1/plots_paper/sc1_main_bars_fedavg.png
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_p = argparse.ArgumentParser(); _p.add_argument("--ymax", type=float, default=0, help="same y-axis top for all panels")
_p.add_argument("--ytop", default="", help="y-axis top per horizon, e.g. '1=5,6=60,24=120'")
a = _p.parse_args()
YTOP = {int(k): float(v) for k, v in (x.split("=") for x in a.ytop.split(",") if x)}
FL = ("FedAvg mu=0", "FedAvg")
F = Path("sc1_fixed_test")
FILES = {1: "eval_per_seed.csv", 6: "eval_h6_per_seed.csv", 24: "eval_h24_per_seed.csv"}
COL = {"Local": "#a6a6a6", "FL": "#2E75B6", "Centralized": "#D93025"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
fig, axes = plt.subplots(2, 3, figsize=(21, 13), facecolor="white")
for j, (H, f) in enumerate(FILES.items()):
    R = pd.read_csv(F / f).groupby(["org", "method"]).new_mse.mean()
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        if (org, "Centralized") in R.index:
            cen = R[(org, "Centralized")]
        else:
            c = pd.concat([pd.read_csv(F / f"central_h32_b32_d0.1_lr0.001_h{H}" / f"s{s}" / "summary.csv") for s in (7, 42, 123, 2024)])
            c = c[c.org == org]; assert len(c) == 4, (H, org); cen = float(c.test_mse.mean())
        vals = {"Centralized": cen, "Local": R[(org, "Local")], "FL": R[(org, FL[0])]}      # order
        ax = axes[i, j]
        bars = ax.bar(range(3), list(vals.values()), 0.6, color=[COL[k] for k in vals], edgecolor="white", zorder=2)
        top = YTOP.get(H) or a.ymax or max(vals.values()) * 1.2
        for b, v in zip(bars, vals.values()):
            ax.text(b.get_x() + b.get_width() / 2, v + top * 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=25,
                    color="black", clip_on=False, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))          # always on top of the bar, not bold
        ax.set_xticks(range(3), ["Centralized", "Local", "FedAvg\n($\\mu$ = 0)"], fontsize=25)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=25); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=25, fontweight="bold", pad=20)   # room for values above the axis
        if j == 0:
            ax.set_ylabel(r"City-wide test MSE ($\mu$g/m$^3$)$^2$", fontsize=25)
        print(f"{title:6s} {H:2d} h: " + " | ".join(f"{k} {v:.3f}" for k, v in vals.items()))
fig.text(0.5, 0.005, "FedAvg (μ = 0), selected at 1 h and kept fixed for 6 h and 24 h. Mean over 4 seeds.",
         ha="center", fontsize=25, style="italic")   # shorter footnote, no y-axis ranges
fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.6, w_pad=1.4)
OUT = Path("scenario-1/plots_paper/sc1_main_bars_fedavg" + ("_y" + "-".join(f"{t:g}" for t in YTOP.values()) if YTOP else f"_y{a.ymax:g}" if a.ymax else "") + ".png")
fig.savefig(OUT, dpi=300, facecolor="white")          # PNG only
print("saved ->", OUT)
