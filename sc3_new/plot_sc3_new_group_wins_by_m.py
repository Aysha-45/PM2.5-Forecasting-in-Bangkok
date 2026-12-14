"""SC3 new (GROUP level): number of district groups (of 6) where federation beats Local, for every m (1..6) and every FL
setting (FedAvg, FedProx mu 0.01 / 0.1 / 1.0), BMA and OpenAQ. A group counts when the FL test error (mean over
4 seeds) is below the Local test error at the same m. Default 1 h horizon, MAE .
Results: sc3_new_runs_h{H}/results_sc3_new[_h{H}].csv. No training.

    cd sc3_new && python3 -u plot_sc3_new_group_wins_by_m.py --horizon 1 2>&1 | tee plots/sc3_new_group_wins_by_m_h1_mae.log
-> plots/sc3_new_group_wins_by_m_h{H}_{metric}.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
_p = argparse.ArgumentParser()
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
_p.add_argument("--metric", default="mae", choices=("mae", "mse"))
a = _p.parse_args()
COL = f"test_{a.metric}"
OUT = HERE / "plots" / f"sc3_new_group_wins_by_m_h{a.horizon}_{a.metric}"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
R = pd.read_csv(HERE / f"sc3_new_runs_h{a.horizon}" / ("results_sc3_new.csv" if a.horizon == 1 else f"results_sc3_new_h{a.horizon}.csv"))
R = R[(R.horizon_h == a.horizon) & (R.group != "ALL 6")]
METH = [("FedAvg", "FedAvg"), ("FedProx 0.01", r"FedProx $\mu$=0.01"), ("FedProx 0.1", r"FedProx $\mu$=0.1"),
        ("FedProx 1.0", r"FedProx $\mu$=1.0")]
COLS = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]
rows = []
for org in ("bma", "openaq"):
    t = R[R.client == org]
    L = t[t.method == "Local"].set_index(["m", "group"])[COL]
    for k, _ in METH:
        F = t[t.method == k].set_index(["m", "group"])[COL]
        w = (F < L).groupby(level=0).sum()
        rows += [{"client": org, "method": k, "m": int(m), "groups_improved": int(n)} for m, n in w.items()]
W = pd.DataFrame(rows); W.to_csv(f"{OUT}.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(17, 6.4), facecolor="white", sharey=True)
x, bw = np.arange(1, 7), 0.2
for ax, (org, title) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
    for k, ((meth, lab), c) in enumerate(zip(METH, COLS)):
        v = W[(W.client == org) & (W.method == meth)].set_index("m").groups_improved.reindex(x)
        b = ax.bar(x + (k - 1.5) * bw, v, bw * 0.9, color=c, edgecolor="white", label=lab, zorder=2)
        for r, n in zip(b, v):
            ax.annotate(f"{n}", (r.get_x() + r.get_width() / 2, n), xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=12, fontweight="bold")
    ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14)
    ax.set_ylim(0, 6.9); ax.set_yticks(range(7)); ax.tick_params(axis="y", labelsize=13)
    ax.axhline(3, color="#aaaaaa", ls=":", lw=1, zorder=1)
    ax.set_title(f"{title}, {a.horizon}-hour horizon", fontsize=16, fontweight="bold")
    ax.grid(axis="y", alpha=0.2, zorder=0)
axes[0].set_ylabel("Groups (of 6) where FL beats Local", fontsize=14)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=13, frameon=False,
           bbox_to_anchor=(0.5, 1.0))
fig.suptitle(f"SC3 (group level): groups where federation beats Local by test {a.metric.upper()}, per m "
             f"(m most-correlated groups averaged), mean over 4 seeds", fontsize=15, fontweight="bold", y=1.06)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(f"{OUT}.png", dpi=250, bbox_inches="tight", facecolor="white")      # PNG only
print(W.pivot_table(index=["client", "method"], columns="m", values="groups_improved").to_string())
print("saved ->", f"{OUT}.png/.csv")
