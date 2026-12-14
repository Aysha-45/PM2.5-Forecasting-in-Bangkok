"""SC3 / SC4, one FL setting only: FedProx mu = 0.1 (fixed from the SC2 1 h tuning) vs Local, with m on the x-axis.
Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h. At each m = 0..5: bar = (Local MSE - FedProx MSE) / Local MSE x 100 of the
6-group mean MSE (each group = mean over 4 seeds); SC3 (correlated groups) and SC4 (neighbour groups) side by side;
m = 0 is the same run for both (one grey bar). Under each bar: number of groups (of 6) where FedProx is lower.
Data: heatmap_{1,6,24}h_fl_vs_local_mu0.1_mse.csv (from plot_24h_fl_vs_local_heatmap.py). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_fl_vs_local_by_m.py 2>&1 | tee sc3_sc4_new_compare/fl_vs_local_by_m_mu0.1_mse.log
-> sc3_sc4_new_compare/fl_vs_local_by_m_mu0.1_mse.{png,csv}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import argparse

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser(); _p.add_argument("--horizons", default="1,6,24", help="e.g. 24")
SEL = tuple(int(h) for h in argparse.ArgumentParser.parse_args(_p).horizons.split(","))
HS, MS, FS = (1, 6, 24), range(6), 22
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.concat([pd.read_csv(P / f"sc3_sc4_new_compare/heatmap_{h}h_fl_vs_local_mu0.1_mse.csv").assign(horizon_h=h) for h in HS])
S = D.groupby(["horizon_h", "client", "scenario", "m"]).agg(local=("local_mse", "mean"), fl=("fedprox_mse", "mean"),
                                                             won=("fedprox_lower", "sum"), n=("group", "count")).reset_index()
assert (S.n == 6).all()
S["pct"] = 100 * (S.local - S.fl) / S.local
OUT = P / "sc3_sc4_new_compare" / ("fl_vs_local_by_m_mu0.1_mse" + ("" if SEL == HS else "_" + "-".join(f"{h}h" for h in SEL)))
S.round(3).to_csv(f"{OUT}.csv", index=False)
COL = {"SC3": "#2E75B6", "SC4": "#9DC3E6", "m0": "#8c8c8c"}
bw = 0.38
fig, axes = plt.subplots(2, len(SEL), figsize=(26 if len(SEL) == 3 else 9.5 * len(SEL) + 4, 13.5), facecolor="white", squeeze=False)
if len(SEL) == 1:                                   # one horizon: BMA and OpenAQ side by side
    fig.clf(); axes = fig.subplots(1, 2, squeeze=False).T; fig.set_size_inches(22, 8.5)
for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate(SEL):
        ax = axes[i, j]; d = S[(S.client == org) & (S.horizon_h == H)]
        lo = -0.12 * max(5.0, float(d.pct.max())) if d.pct.min() > 0 else min(-5.0, float(np.floor(d.pct.min() / 5) * 5)) - 6; hi = max(5.0, float(np.ceil(d.pct.max() / 5) * 5)) + 5
        ax.axhline(0, color="black", lw=1.2, zorder=1)
        for m in MS:
            parts = [("m0", 0.0, d[(d.scenario == "SC3") & (d.m == 0)].iloc[0])] if m == 0 else \
                    [(sc, (k - 0.5) * bw, d[(d.scenario == sc) & (d.m == m)].iloc[0]) for k, sc in enumerate(("SC3", "SC4"))]
            for key, off, r in parts:
                xx = m + off
                ax.bar(xx, r.pct, bw * 0.92, color=COL[key], edgecolor="white", zorder=2)
                ax.text(xx, r.pct + (hi - lo) * (0.012 if r.pct >= 0 else -0.012), f"{r.pct:.1f}", ha="center",
                        va="bottom" if r.pct >= 0 else "top", fontsize=FS * 0.62, zorder=3)
                ax.text(xx, lo + (hi - lo) * 0.015, f"{int(r.won)}/6", ha="center", va="bottom", fontsize=FS * 0.55,
                        color="#444444", zorder=3)
        ax.set_xticks(list(MS), [f"m = {m}" for m in MS], fontsize=FS * 0.85)
        ax.set_ylim(lo, hi); ax.tick_params(axis="y", labelsize=FS * 0.85); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=FS, fontweight="bold")
        if (j == 0 and len(SEL) > 1) or (len(SEL) == 1 and i == 0):
            ax.set_ylabel("Lower MSE with FedProx than Local (%)", fontsize=FS * 0.85)
        print(f"{title:6s} {H:2d} h: " + " | ".join(f"{r.scenario} m{r.m} {r.pct:+.1f}% {int(r.won)}/6" for r in d.itertuples()
                                                   if not (r.m == 0 and r.scenario == "SC4")))
fig.legend(handles=[Patch(color=COL["m0"], label="m = 0 (no partner; same run for SC3 and SC4)"),
                    Patch(color=COL["SC3"], label="SC3 (correlated groups)"), Patch(color=COL["SC4"], label="SC4 (neighbour groups)")],
           loc="upper center", ncol=3, fontsize=FS * 0.9, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.005, "FedProx μ = 0.1, fixed from the SC2 1-hour tuning. Bar = (Local MSE − FedProx MSE) / Local MSE × 100 of the 6-group "
         "mean MSE (above 0 = FedProx lower error);\nx/6 under each bar = number of district groups where FedProx is lower. "
         "m = number of partner groups. Group MSE = mean over 4 seeds.", ha="center", fontsize=FS * 0.72, style="italic", linespacing=1.4)
fig.tight_layout(rect=(0, 0.09 if len(SEL) == 1 else 0.05, 1, 0.92 if len(SEL) == 1 else 0.95), h_pad=2.0, w_pad=1.5)
fig.savefig(f"{OUT}.png", dpi=200, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
