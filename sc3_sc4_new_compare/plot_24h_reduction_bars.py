"""24 h claim as bars: per district group, how much lower is FedProx's (mu = 0.1) test MSE than Local's, in %,
averaged over m = 0..5 (bar), with whiskers from the smallest to the largest reduction over the 6 m. A whisker entirely
above 0 = FedProx lower at every m. Panels: BMA / OpenAQ; bars: SC3 (correlated groups) / SC4 (neighbour groups).
Data: heatmap_{H}h_fl_vs_local_mu0.1_mse.csv (4-seed mean MSE per group and m, from plot_24h_fl_vs_local_heatmap.py).

    cd <project> && python3 -u sc3_sc4_new_compare/plot_24h_reduction_bars.py 2>&1 | tee sc3_sc4_new_compare/reduction_bars_24h_mu0.1_mse.log
-> sc3_sc4_new_compare/reduction_bars_{H}h_mu0.1_mse.{png,csv}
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
S = D.groupby(["client", "scenario", "group"]).agg(mean=("pct", "mean"), lo=("pct", "min"), hi=("pct", "max"),
                                                   won=("fedprox_lower", "sum")).reset_index()
OUT = P / "sc3_sc4_new_compare" / f"reduction_bars_{H}h_mu0.1_mse"
S.round(3).to_csv(f"{OUT}.csv", index=False)
COL = {"SC3": "#2E75B6", "SC4": "#9DC3E6"}
x, bw = np.arange(6), 0.38
ylo = min(-6.0, float(np.floor(S.lo.min() / 5) * 5) - 4); yhi = float(np.ceil(S.hi.max() / 5) * 5) + 6
fig, axes = plt.subplots(1, 2, figsize=(24, 9.5), facecolor="white", sharey=True)
for ax, (org, title) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
    ax.axhline(0, color="black", lw=1.2, zorder=1)
    for k, sc in enumerate(("SC3", "SC4")):
        s = S[(S.client == org) & (S.scenario == sc)].set_index("group").reindex(GROUPS)
        xs = x + (k - 0.5) * bw
        ax.bar(xs, s["mean"], bw * 0.92, color=COL[sc], edgecolor="white", zorder=2)
        ax.errorbar(xs, s["mean"], yerr=[s["mean"] - s.lo, s.hi - s["mean"]], fmt="none", ecolor="#222222", capsize=7,
                    lw=1.8, zorder=3)
        for xx, (g, r) in zip(xs, s.iterrows()):
            ax.text(xx, max(r.hi, r["mean"]) + (yhi - ylo) * 0.015, f"{r['mean']:.1f}", ha="center", va="bottom",
                    fontsize=FS * 0.75, zorder=4)
            ax.text(xx, ylo + (yhi - ylo) * 0.02, f"{int(r.won)}/6", ha="center", va="bottom", fontsize=FS * 0.62,
                    color="#444444", zorder=4)
        print(f"{title:6s} {sc}: " + " | ".join(f"{l} {r['mean']:+.1f}% [{r.lo:+.1f}, {r.hi:+.1f}] won {int(r.won)}/6"
                                               for l, (g, r) in zip(LAB, s.iterrows())))
    ax.set_xticks(x, LAB, fontsize=FS * 0.9)
    ax.set_ylim(ylo, yhi); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_title(title, fontsize=FS * 1.1, fontweight="bold")
axes[0].set_ylabel("Lower MSE with FedProx than Local (%)", fontsize=FS)
fig.legend(handles=[Patch(color=COL["SC3"], label="SC3 (correlated groups)"), Patch(color=COL["SC4"], label="SC4 (neighbour groups)")],
           loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, f"{H}-hour horizon, FedProx μ = 0.1. Bar = mean over m = 0–5 of (Local MSE − FedProx MSE) / Local MSE × 100; "
         "whisker = smallest to largest over the 6 m (whole whisker above 0 = FedProx lower at every m);\n"
         "x/6 at the bottom = number of m where FedProx is lower. Group MSE = mean over 4 seeds.",
         ha="center", fontsize=FS * 0.72, style="italic", linespacing=1.4)
fig.tight_layout(rect=(0, 0.07, 1, 0.93), w_pad=2)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
