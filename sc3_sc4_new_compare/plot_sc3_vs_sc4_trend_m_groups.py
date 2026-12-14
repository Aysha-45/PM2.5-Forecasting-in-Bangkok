"""SC3 vs SC4 per district group: FL test error against m = 0..5, as % of its m = 0 value
(100 = no partner groups; below 100 = partners help). One figure per client; rows = the 6 groups, columns = 1 / 6 / 24 h;
ONE y-axis for every panel of both figures. FL = FedProx mu = 0.01 at every horizon (SC2 1-hour optimum).
Circles = common points: m = 0 (same run for SC3 and SC4) and m = 5 (same input: all five other groups).
Mean over 4 seeds. Data: gain_vs_local_m0_{metric}_groups_SC3-SC4.csv (results CSVs; no training).
Points outside the y-axis are drawn at the edge with their value written.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_trend_m_groups.py 2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_trend_m_groups_mae.log
-> sc3_sc4_new_compare/sc3_vs_sc4_trend_m_groups_{bma,openaq}_mae.png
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
_p.add_argument("--metric", default="mae", choices=("mae",))
_p.add_argument("--ylim", default="70,140")
a = _p.parse_args()
FL, MET = "FedProx 0.01", a.metric.upper()
LO, HI = (float(v) for v in a.ylim.split(","))
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
STY = {"SC3": ("#c0392b", "SC3 (correlation-ranked partners)"), "SC4": ("#5aa02c", "SC4 (distance-ranked partners)")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / f"sc3_sc4_new_compare/gain_vs_local_m0_{a.metric}_groups_SC3-SC4.csv")
D = D[D.method == FL]
x, rows = np.arange(6), []
for org, title in (("bma", "BMA"), ("openaq", "OpenAQ")):
    fig, axes = plt.subplots(6, 3, figsize=(16, 22), facecolor="white", sharey=True)
    for i, g in enumerate(GROUPS):
        for j, h in enumerate((1, 6, 24)):
            ax = axes[i, j]
            ax.axhline(100, color="black", lw=0.9, zorder=1)
            Y = {}
            for sc in ("SC3", "SC4"):
                s = D[(D.scenario == sc) & (D.client == org) & (D.horizon_h == h) & (D.group == g)].set_index("m")[a.metric].reindex(x)
                Y[sc] = 100 * s / s[0]
                col, _ = STY[sc]
                ax.plot(x, np.clip(Y[sc].values, LO, HI), color=col, marker="o", ms=6, lw=2.4, zorder=3)
                for m, v in Y[sc].items():
                    if v > HI or v < LO:
                        ax.annotate(f"{v:.0f}", (m, HI if v > HI else LO), xytext=(4, -12 if v > HI else 4), textcoords="offset points",
                                    fontsize=10, color=col, fontweight="bold", annotation_clip=False)
                rows += [{"client": title, "group": g, "horizon_h": h, "scenario": sc, "m": int(m), a.metric: round(float(s[m]), 4),
                          "pct_of_m0": round(float(Y[sc][m]), 2)} for m in x]
            for m in (0, 5):
                ax.plot(m, np.clip(np.mean([Y["SC3"][m], Y["SC4"][m]]), LO, HI), marker="o", ms=15, mfc="none", mec="#222222",
                        mew=1.4, zorder=4)
            d1 = Y["SC4"][1] - Y["SC3"][1]
            ax.text(0.97, 0.95, f"m=1: SC4$-$SC3 {d1:+.1f}", transform=ax.transAxes, ha="right", va="top", fontsize=10.5,
                    color="#333333", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)
            ax.set_xticks(x, [str(m) for m in x], fontsize=12); ax.set_xlim(-0.3, 5.3); ax.set_ylim(LO, HI)
            ax.tick_params(axis="y", labelsize=11.5); ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(f"{h}-hour horizon", fontsize=17, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{g}\n{MET}, % of m = 0", fontsize=13)
            if i == 5:
                ax.set_xlabel("m (partner groups)", fontsize=13)
            print(f"{title:6s} {g:18s} {h:2d} h: SC3 " + " ".join(f"{v:6.1f}" for v in Y["SC3"]) + " | SC4 "
                  + " ".join(f"{v:6.1f}" for v in Y["SC4"]))
    fig.legend(handles=[Line2D([], [], color=STY["SC3"][0], marker="o", ms=7, lw=2.4, label=STY["SC3"][1]),
                        Line2D([], [], color=STY["SC4"][0], marker="o", ms=7, lw=2.4, label=STY["SC4"][1]),
                        Line2D([], [], ls="", marker="o", ms=13, mfc="none", mec="#222222", mew=1.4,
                               label="common point (m = 0: same run; m = 5: same input)")],
               loc="upper center", ncol=3, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"{title}: FL test {MET} per district group against the number of partner groups m (FedProx $\\mu$ = 0.01; "
                 "100 = no partners, below 100 = partners help), mean over 4 seeds", fontsize=16, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=1.2, w_pad=1.0)
    OUT = P / "sc3_sc4_new_compare" / f"sc3_vs_sc4_trend_m_groups_{org}_{a.metric}.png"
    fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
    plt.close(fig)
    print("saved ->", OUT)
pd.DataFrame(rows).to_csv(P / "sc3_sc4_new_compare" / f"sc3_vs_sc4_trend_m_groups_{a.metric}.csv", index=False)
