"""SC3 vs SC4 error against m = 0..5: one line per scenario,
common start (m = 0, no partners: the same run) and common end (m = 5, all five other groups: the same input), circled.
y = FL test error as % of its m = 0 value (100 = no partner groups; below 100 = partners help), so all panels share one
y-axis. FL = FedProx with the mu taken from SC2 (0.01 at 1 h / 6 h, 0.1 at 24 h). Mean over the 6 district groups
('ALL 6') and 4 seeds. Grey band = +-1 seed SD of FL at m = 0 (run-to-run noise). Results CSVs only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_trend_m.py --metric mse 2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_trend_m_mse.log
-> sc3_sc4_new_compare/sc3_vs_sc4_trend_m_{metric}.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser(); _p.add_argument("--metric", default="mse", choices=("mse", "mae"))
_p.add_argument("--mu", default="sc2", choices=("sc2", "0.01"), help="0.01: FedProx 0.01 at every horizon")
a = _p.parse_args()
HS, SEEDS = (1, 6, 24), (7, 42, 123, 2024)
MUV = {1: "0.01", 6: "0.01", 24: "0.1"} if a.mu == "sc2" else {h: "0.01" for h in (1, 6, 24)}
MU = {h: f"FedProx {v}" for h, v in MUV.items()}
COL, MET = f"test_{a.metric}", a.metric.upper()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
A = lambda R: R[(R.group == "ALL 6") & (R.m <= 5)]
D = {"SC3": pd.concat([A(M0), A(R3)]), "SC4": pd.concat([A(M0), A(R4)])}
STY = {"SC3": ("#c0392b", "SC3 (correlation-ranked partners)"), "SC4": ("#5aa02c", "SC4 (distance-ranked partners)")}


def fl_sd_pct(h, org):
    R = P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    v = []
    for s in SEEDS:
        t = pd.read_csv(R / f"fl_s{s}_mu{MUV[h]}" / "per_location_fedavg_summary.csv")
        v.append(t[t.org == org][COL].mean())
    return 100 * np.std(v, ddof=1) / np.mean(v)


x, rows, Y = np.arange(6), [], {}
for sc in ("SC3", "SC4"):
    for h in HS:
        for org in ("bma", "openaq"):
            s = D[sc][(D[sc].horizon_h == h) & (D[sc].client == org) & (D[sc].method == MU[h])].set_index("m")[COL].reindex(x)
            assert s.notna().all(), (sc, h, org)
            Y[sc, h, org] = 100 * s / s[0]
            rows += [{"scenario": sc, "horizon_h": h, "client": org, "fl": MU[h], "m": int(m), a.metric: round(float(s[m]), 4),
                      "pct_of_m0": round(float(Y[sc, h, org][m]), 2)} for m in x]
lo = min(v.min() for v in Y.values()); hi = max(v.max() for v in Y.values())
lim = (np.floor((min(lo, 95) - 2) / 5) * 5, np.ceil((max(hi, 105) + 2) / 5) * 5)     # room for the circles

fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="white", sharey=True)
for j, h in enumerate(HS):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        sd = fl_sd_pct(h, org)
        ax.axhspan(100 - sd, 100 + sd, color="#d9d9d9", alpha=0.6, zorder=0)
        ax.axhline(100, color="black", lw=0.9, zorder=1)
        for sc in ("SC3", "SC4"):
            col, lab = STY[sc]
            ax.plot(x, Y[sc, h, org].values, color=col, marker="o", ms=8, lw=2.8, zorder=3, label=lab)
        for m in (0, 5):                                # common points: m = 0 (same run), m = 5 (same input)
            yv = np.mean([Y["SC3", h, org][m], Y["SC4", h, org][m]])
            ax.plot(m, yv, marker="o", ms=22, mfc="none", mec="#222222", mew=1.8, zorder=4)
        d1 = Y["SC4", h, org][1] - Y["SC3", h, org][1]
        ax.text(0.98, 0.96, f"m = 1: SC4 $-$ SC3 = {d1:+.1f} %", transform=ax.transAxes, ha="right", va="top", fontsize=12.5,
                color="#333333", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=5)
        print(f"{title:6s} {h:2d} h ({MU[h]}, FL m0 seed SD {sd:.1f} %): SC3 " + " ".join(f"{v:6.1f}" for v in Y["SC3", h, org])
              + " | SC4 " + " ".join(f"{v:6.1f}" for v in Y["SC4", h, org]) + f" | m1 gap SC4-SC3 {d1:+.1f} %")
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.4, 5.4); ax.set_ylim(*lim)
        ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
        ax.set_title(f"{title}, {h}-hour horizon (FedProx $\\mu$={MUV[h]})", fontsize=17, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"FL test {MET}, % of its value at m = 0", fontsize=15)
fig.legend(handles=[Line2D([], [], color=STY["SC3"][0], marker="o", ms=8, lw=2.8, label=STY["SC3"][1]),
                    Line2D([], [], color=STY["SC4"][0], marker="o", ms=8, lw=2.8, label=STY["SC4"][1]),
                    Line2D([], [], ls="", marker="o", ms=16, mfc="none", mec="#222222", mew=1.8,
                           label="common point (m = 0: same run; m = 5: same input)"),
                    Patch(color="#d9d9d9", label="$\\pm$1 seed SD at m = 0 (noise)")],
           loc="upper center", ncol=4, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle(f"SC3 vs SC4: FL test {MET} against the number of partner groups m (100 = no partners; below 100 = partners "
             "help), mean over the 6 district groups and 4 seeds", fontsize=17.5, fontweight="bold", y=0.995)
fig.text(0.5, 0.006, "m = number of other district groups whose average PM$_{2.5}$ is added. FL = FedProx with $\\mu$ taken "
         + ("from SC2 (not tuned for SC3 / SC4)." if a.mu == "sc2" else "= 0.01 at every horizon (SC2 1-hour optimum)."), ha="center", fontsize=13, style="italic")
fig.tight_layout(rect=(0, 0.025, 1, 0.925), h_pad=2.0)
OUT = P / "sc3_sc4_new_compare" / (f"sc3_vs_sc4_trend_m_{a.metric}" + ("" if a.mu == "sc2" else f"_mu{a.mu}"))
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print("saved ->", f"{OUT}.png/.csv; y-axis", lim)
