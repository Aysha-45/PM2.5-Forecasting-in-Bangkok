"""Trend of FL error with m (number of partner groups), SC3 vs SC4 on one panel.
Rows = BMA / OpenAQ, columns = 1 h / 6 h / 24 h. y = mean test MSE over the 6 groups (ALL 6), x = m = 1..6.
Lines: SC3 and SC4 for the best FL setting per horizon (FedProx mu 0.01 at 1 h / 6 h, 0.1 at 24 h); shaded band =
mean +- 1 SD over the 4 seeds (seed noise). Grey dotted = Local (SC3) for reference. If a line moves less than its band,
the change with m is within seed noise. Per-seed values: per_location_fedavg_summary.csv / *_local_per_district_mae.csv
of each run (no training). Check: 4-seed mean equals the 'ALL 6' row of the results CSVs.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_fl_trend_by_m.py 2>&1 | tee sc3_sc4_new_compare/fl_trend_by_m.log
-> sc3_sc4_new_compare/fl_trend_by_m.{png,csv}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
SEEDS, MS = (7, 42, 123, 2024), range(1, 7)
MU = {1: "0.01", 6: "0.01", 24: "0.1"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def run_dir(sc, H, m):
    return (P / f"sc3_new/sc3_new_runs_h{H}/runs/sc3_m{m}/h{H}") if sc == "SC3" else (P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h{H}")


rows = []
for sc in ("SC3", "SC4"):
    for H in (1, 6, 24):
        for m in MS:
            R = run_dir(sc, H, m)
            for s in SEEDS:
                t = pd.read_csv(R / f"fl_s{s}_mu{MU[H]}" / "per_location_fedavg_summary.csv")
                for org in ("bma", "openaq"):
                    z = t[t.org == org]; assert len(z) == 6, (sc, H, m, s, org)
                    rows.append((sc, H, org, "FL", m, s, z.test_mse.mean()))
                    l = pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv"); assert len(l) == 6
                    rows.append((sc, H, org, "Local", m, s, l.test_mse.mean()))
T = pd.DataFrame(rows, columns=["sc", "H", "org", "method", "m", "seed", "mse"])
A = T.groupby(["sc", "H", "org", "method", "m"]).mse.agg(["mean", "std"]).reset_index()

# check against the saved 'ALL 6' rows
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in (1, 6, 24)])
err = []
for sc, R in (("SC3", R3), ("SC4", R4)):
    for _, r in A[(A.sc == sc)].iterrows():
        meth = "Local" if r.method == "Local" else f"FedProx {MU[r.H]}"
        v = R[(R.m == r.m) & (R.horizon_h == r.H) & (R.client == r.org) & (R.group == "ALL 6") & (R.method == meth)].test_mse
        err.append(abs(float(v.iloc[0]) - r["mean"]))
print(f"check: 4-seed mean vs saved ALL 6 value, max |diff| = {max(err):.4f}")
assert max(err) < 0.01

OUT = P / "sc3_sc4_new_compare" / "fl_trend_by_m"
A.round(3).to_csv(f"{OUT}.csv", index=False)
STY = {"SC3": ("#2a78d6", "-", "o"), "SC4": ("#e8822d", "--", "s")}
fig, axes = plt.subplots(2, 3, figsize=(18, 10), facecolor="white")
x = np.array(list(MS))
for j, H in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        for sc in ("SC3", "SC4"):
            d = A[(A.sc == sc) & (A.H == H) & (A.org == org) & (A.method == "FL")].sort_values("m")
            col, ls, mk = STY[sc]
            ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"], color=col, alpha=0.15, lw=0)
            ax.plot(x, d["mean"], color=col, ls=ls, marker=mk, ms=9, lw=2.6, zorder=3)
            print(f"{title:6s} {H:2d} h {sc}: FedProx {MU[H]} by m = " + ", ".join(f"{v:.2f}" for v in d["mean"])
                  + f" | range {d['mean'].max() - d['mean'].min():.2f}, mean seed SD {d['std'].mean():.2f}")
        loc = A[(A.sc == "SC3") & (A.H == H) & (A.org == org) & (A.method == "Local")].sort_values("m")
        ax.plot(x, loc["mean"], color="#666666", ls=":", marker="^", ms=7, lw=2, zorder=2)
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(0.7, 6.3)
        ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
        ax.set_title(f"{title}, {H}-hour horizon, FedProx $\\mu$={MU[H]}", fontsize=17, fontweight="bold")
        if j == 0:
            ax.set_ylabel(r"Mean test MSE over 6 groups ($\mu$g/m$^3$)$^2$", fontsize=14)
fig.legend(handles=[Line2D([], [], color=STY["SC3"][0], ls="-", marker="o", ms=9, lw=2.6, label="SC3 FL (correlation-ranked)"),
                    Line2D([], [], color=STY["SC4"][0], ls="--", marker="s", ms=9, lw=2.6, label="SC4 FL (distance-ranked)"),
                    Line2D([], [], color="#666666", ls=":", marker="^", ms=7, lw=2, label="Local (SC3)"),
                    Patch(color="#999999", alpha=0.3, label="shaded: $\\pm$1 SD over 4 seeds")],
           loc="upper center", ncol=4, fontsize=15, frameon=False, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("FL test MSE against the number of partner groups m (mean over the 6 district groups, 4 seeds)",
             fontsize=18, fontweight="bold", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=2.0)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
