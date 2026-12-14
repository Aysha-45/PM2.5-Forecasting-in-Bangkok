"""SC1 city-wide test MSE, one figure: rows = BMA / OpenAQ, columns = 1 h / 6 h / 24 h (fixed test data, mean of 4 seeds).
Bars = FedAvg / FedProx (mu = 0.01, 0.1, 1.0); dashed lines = Local and Centralized. No training: reads
sc1_fixed_test/eval_per_seed.csv, eval_h6_per_seed.csv, eval_h24_per_seed.csv (new_mse); 6 h / 24 h Centralized
(cross-source, SC1 1 h setting h32 b32 lr 0.001 dropout 0.1, 100 epochs) from
sc1_fixed_test/central_h32_b32_d0.1_lr0.001_h{6,24}/s{seed}/summary.csv (test_mse, trained and tested on the fixed data).

    cd <project> && python3 -u scenario-1/plot_sc1_mse_grid_horizons.py 2>&1 | tee scenario-1/plots_paper/sc1_mse_grid_horizons.log
-> scenario-1/plots_paper/sc1_mse_grid_horizons.{png,pdf}
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_p = argparse.ArgumentParser()
_p.add_argument("--fixed", default="", help="FL setting fixed from the 1 h tuning, e.g. 'FedAvg mu=0': 1 h shows all mu, "
                "6 h / 24 h only this one")
a = _p.parse_args()
OUT = Path("scenario-1/plots_paper/sc1_mse_grid_horizons" + ("_fixed_" + a.fixed.split()[0].lower() if a.fixed else ""))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
FILES = {1: "eval_per_seed.csv", 6: "eval_h6_per_seed.csv", 24: "eval_h24_per_seed.csv"}
MUS = [("FedAvg mu=0", "FedAvg"), ("FedProx mu=0.01", "FedProx\n$\\mu$=0.01"), ("FedProx mu=0.1", "FedProx\n$\\mu$=0.1"),
       ("FedProx mu=1.0", "FedProx\n$\\mu$=1.0")]
SHADES = ["#5B9BD5", "#2E75B6", "#1F4E79", "#0E2A47"]
GREY, RED = "#808285", "#D93025"

fig, axes = plt.subplots(2, 3, figsize=(15, 8.8), facecolor="white")
for j, (H, f) in enumerate(FILES.items()):
    E = pd.read_csv(Path("sc1_fixed_test") / f)
    assert (E.groupby(["org", "method"]).size() == 4).all(), f
    R = E.groupby(["org", "method"]).new_mse.mean()
    for i, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        ax = axes[i, j]
        sel = [(m, lab) for m, lab in MUS if not a.fixed or H == 1 or m == a.fixed]
        fl = [R[(org, m)] for m, _ in sel]
        loc = R[(org, "Local")]
        cen = R[(org, "Centralized")] if (org, "Centralized") in R.index else None
        cfiles = [Path("sc1_fixed_test") / f"central_h32_b32_d0.1_lr0.001_h{H}" / f"s{s}" / "summary.csv" for s in (7, 42, 123, 2024)]
        if cen is None and all(c.exists() for c in cfiles):      # 6 h / 24 h Centralized
            c = pd.concat([pd.read_csv(c) for c in cfiles]); c = c[c.org == org]
            assert len(c) == 4, (H, org)
            cen = float(c.test_mse.mean())
        xs = list(range(len(sel)))
        bars = ax.bar(xs, fl, 0.62 if len(sel) > 1 else 0.5, color=[SHADES[[m for m, _ in MUS].index(m)] for m, _ in sel],
                      edgecolor="white", linewidth=0.8, zorder=2)
        if len(sel) == 1:
            ax.set_xlim(-1.2, 1.2)
        ax.axhline(loc, color=GREY, ls="--", lw=2, zorder=3)
        if cen is not None:
            ax.axhline(cen, color=RED, ls="--", lw=2, zorder=3)
        top = {1: 10, 6: 60, 24: 121}[H]          # y-axis per horizon, same for BMA and OpenAQ
        for b, v in zip(bars, fl):
            y = v                                    # a Local / Centralized line just above the bar: label goes above it
            for L in sorted(x for x in (loc, cen) if x is not None):
                if y - 0.01 * top <= L <= y + 0.11 * top:
                    y = L
            inside = y > 0.90 * top                  # too close to the top of the fixed axis: label inside the bar
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v if inside else y),
                        xytext=(0, -5 if inside else 5), textcoords="offset points", ha="center",
                        va="top" if inside else "bottom", fontsize=14, fontweight="bold",
                        color="white" if inside else "black", zorder=4)
        ax.set_xticks(xs, [lab + ("\n(fixed from 1 h)" if len(sel) == 1 else "") for _, lab in sel], fontsize=14)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=14)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=17, fontweight="bold")
        if j == 0:
            ax.set_ylabel(r"City-wide test MSE ($\mu$g/m$^3$)$^2$", fontsize=15)
        print(f"{title:6s} {H:>2d} h: Local {loc:.3f} | " + " | ".join(f"{m} {v:.3f}" for (m, _), v in zip(sel, fl))
              + (f" | Centralized {cen:.3f}" if cen is not None else " | Centralized: no run"))
fig.legend(handles=[Patch(color=SHADES[1], label="FedAvg/FedProx"), Line2D([], [], color=GREY, ls="--", lw=2, label="Local"),
                    Line2D([], [], color=RED, ls="--", lw=2, label="Centralized")],
           loc="upper center", ncol=3, fontsize=16, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.945), h_pad=1.6, w_pad=1.4)
for ext in ("png",):              # PNG only
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf")
