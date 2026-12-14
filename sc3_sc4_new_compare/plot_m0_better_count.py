"""'Is no partner better?': for each m = 1..5, the number of zone groups (of 6) where m = 0 (no partner group) has a
LOWER test MSE than m partner groups, same method (default FedProx mu = 0.1). Lines: 1 / 6 / 24 h; solid = SC3 (most
correlated), dashed = SC4 (nearest). Panels: BMA / OpenAQ. High line = no partner is better; low line = partners help.
Data: thesis/table_sc3_sc4_all_m_per_group.csv (4-seed mean per group). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_m0_better_count.py 2>&1 | tee sc3_sc4_new_compare/m0_better_count_FedProx.log
-> sc3_sc4_new_compare/m0_better_count_{method}.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--method", default="FedProx", choices=("FedProx", "Local"))
_p.add_argument("--fs", type=float, default=25)
_p.add_argument("--by_horizon", action="store_true", help="3 panels (1 / 6 / 24 h), lines = client x scenario")
a = _p.parse_args()
FS = a.fs
METH = "FedProx 0.1" if a.method == "FedProx" else "Local"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
T = T[T.method == METH]
HC = {1: "#D93025", 6: "#E8A33D", 24: "#2E75B6"}
if a.by_horizon:                                   # one panel per horizon; small x-offsets so overlapping lines stay visible
    LS = {("bma", "SC3"): ("#2E75B6", "-", "o", -0.09), ("bma", "SC4"): ("#2E75B6", "--", "s", -0.03),
          ("openaq", "SC3"): ("#D93025", "-", "o", 0.03), ("openaq", "SC4"): ("#D93025", "--", "s", 0.09)}
    fig, axes = plt.subplots(1, 3, figsize=(32, 10), facecolor="white", sharey=True)
    for ax, H in zip(axes, (1, 6, 24)):
        for (org, sc), (col, ls, mk, dx) in LS.items():
            d = T[(T.client == org) & (T.scenario == sc) & (T.horizon_h == H)].pivot_table(index="group", columns="m", values="test_mse")
            assert len(d) == 6
            n = [int((d[0] < d[m]).sum()) for m in range(1, 6)]
            ax.plot(np.arange(1, 6) + dx, n, ls=ls, marker=mk, color=col, lw=3, ms=12, zorder=3)
            print(f"{H:2d} h {org:6s} {sc} {a.method}: m=0 better in {n} (m=1..5)")
        ax.axhline(3, color="#888888", lw=1.2, ls=":", zorder=1)
        ax.set_ylim(-0.3, 6.3); ax.set_yticks(range(7))
        ax.set_xticks(range(1, 6), [f"m={m}" for m in range(1, 6)], fontsize=FS * 0.9)
        ax.tick_params(axis="y", labelsize=FS * 0.9); ax.grid(alpha=0.3, zorder=0)
        ax.set_title(f"{H}-hour horizon", fontsize=FS * 1.05, fontweight="bold")
    axes[0].set_ylabel("Zone groups where m = 0 is better (of 6)", fontsize=FS * 0.85)
    handles = [Line2D([], [], color=c, ls=l, marker=m_, lw=3, ms=11, label=f"{'BMA' if o_ == 'bma' else 'OpenAQ'}, {sc}")
               for (o_, sc), (c, l, m_, _) in LS.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, prop={"size": FS * 0.9, "weight": "bold"}, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
else:
    fig, axes = plt.subplots(1, 2, figsize=(26, 10), facecolor="white", sharey=True)
    for ax, (org, cl) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
        for sc, ls, mk in (("SC3", "-", "o"), ("SC4", "--", "s")):
            for H, col in HC.items():
                d = T[(T.client == org) & (T.scenario == sc) & (T.horizon_h == H)].pivot_table(index="group", columns="m", values="test_mse")
                assert len(d) == 6
                n = [int((d[0] < d[m]).sum()) for m in range(1, 6)]
                ax.plot(range(1, 6), n, ls=ls, marker=mk, color=col, lw=3, ms=12, zorder=3)
                print(f"{cl:6s} {sc} {H:2d} h {a.method}: groups where m=0 is better, m=1..5: {n}")
        ax.axhline(3, color="#888888", lw=1.2, ls=":", zorder=1)
        ax.set_ylim(-0.3, 6.3); ax.set_yticks(range(7))
        ax.set_xticks(range(1, 6), [f"m={m}" for m in range(1, 6)], fontsize=FS * 0.9)
        ax.tick_params(axis="y", labelsize=FS * 0.9); ax.grid(alpha=0.3, zorder=0)
        ax.set_title(cl, fontsize=FS * 1.05, fontweight="bold")
    axes[0].set_ylabel("Zone groups where m = 0 is better (of 6)", fontsize=FS * 0.85)
    handles = ([Line2D([], [], color=c, lw=4, label=f"{h}-hour") for h, c in HC.items()] +
               [Line2D([], [], color="black", lw=3, ls="-", marker="o", ms=11, label="SC3 (most correlated)"),
                Line2D([], [], color="black", lw=3, ls="--", marker="s", ms=11, label="SC4 (nearest)")])
    fig.legend(handles=handles, loc="upper center", ncol=5, prop={"size": FS * 0.9, "weight": "bold"}, frameon=False,
               bbox_to_anchor=(0.5, 1.0))
meth = "FedProx ($\\mu$ = 0.1)" if a.method == "FedProx" else "Local"
fig.text(0.5, 0.005, f"{meth}. Count of zone groups whose test MSE with no partner group (m = 0) is lower than with m partner groups "
         "(each group: mean over 4 seeds). 6 = no partner is better everywhere; 0 = partners help everywhere.",
         ha="center", fontsize=FS * 0.72, style="italic")
fig.tight_layout(rect=(0, 0.05, 1, 0.9), w_pad=2)
OUT = P / "sc3_sc4_new_compare" / (f"m0_better_count_{a.method}" + ("_by_horizon" if a.by_horizon else "") + ".png")
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
