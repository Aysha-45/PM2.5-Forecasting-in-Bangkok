"""SC3 new vs SC4 new (GROUP level): overall test MAE (ALL 6 groups, mean over 4 seeds) against m, SC3 (correlation-
ranked partner groups) vs SC4 (distance-ranked), one FL setting (default FedProx mu 0.01), BMA and OpenAQ, 1 h and 6 h. At m = 5, 6 both rules select the same groups (identical
inputs), so the curves must meet there. Results CSVs only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_mae_vs_m.py 2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_mae_vs_m.log
-> sc3_sc4_new_compare/sc3_vs_sc4_mae_vs_m_{method}.{png,csv}
"""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--method", default="FedProx 0.01")
_p.add_argument("--group", default="ALL 6")
a = _p.parse_args()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
rows = []
for H in (1, 6):
    r3 = pd.read_csv(P / f"sc3_new/sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
    for sc, r in (("SC3", r3[r3.horizon_h == H]), ("SC4", R4[R4.horizon_h == H])):
        t = r[(r.group == a.group) & (r.method == a.method)]
        rows += [{"H": H, "scenario": sc, "client": c, "m": int(m), "test_mae": v}
                 for c, m, v in zip(t.client, t.m, t.test_mae)]
T = pd.DataFrame(rows)
tag = a.method.replace(" ", "").replace(".", "p") + ("" if a.group == "ALL 6" else "_" + a.group.replace(" ", ""))
OUT = P / "sc3_sc4_new_compare" / f"sc3_vs_sc4_mae_vs_m_{tag}"
T.pivot_table(index=["H", "client", "m"], columns="scenario", values="test_mae").round(4).to_csv(f"{OUT}.csv")

fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), facecolor="white")
ml = a.method.replace("FedProx ", "FedProx $\\mu$=")
for i, H in enumerate((1, 6)):
    for j, (c, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        for sc, col, mk in (("SC3", "#2a78d6", "o"), ("SC4", "#e8822d", "s")):
            v = T[(T.H == H) & (T.client == c) & (T.scenario == sc)].sort_values("m")
            ax.plot(v.m, v.test_mae, color=col, marker=mk, ms=9, lw=2.2,
                    label="SC3 (correlation-ranked)" if sc == "SC3" else "SC4 (distance-ranked)")
            for m, y in zip(v.m, v.test_mae):
                ax.annotate(f"{y:.3f}", (m, y), xytext=(0, 9 if sc == "SC4" else -16), textcoords="offset points",
                            ha="center", fontsize=10.5, color=col, fontweight="bold")
        ax.axvspan(4.5, 6.5, color="#eeeeee", zorder=0)
        ax.text(5.5, 0.97, "same partner groups\n(identical input)", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=11, color="#555555")
        ax.set_xlim(0.5, 6.5); ax.set_xticks(range(1, 7), [f"m = {m}" for m in range(1, 7)], fontsize=12)
        ax.tick_params(axis="y", labelsize=11)
        lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.15 * (hi - lo), hi + 0.35 * (hi - lo))
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=15, fontweight="bold")
        ax.set_ylabel(r"Test MAE ($\mu$g/m$^3$)", fontsize=13)
        ax.grid(alpha=0.25)
        if i == 0 and j == 0:
            ax.legend(loc="lower left", fontsize=12, frameon=False)
fig.suptitle(f"SC3 vs SC4 (group level): test MAE against the number of partner groups m, {ml}, "
             f"{'mean of all 6 groups' if a.group == 'ALL 6' else a.group} (mean over 4 seeds)",
             fontsize=14.5, fontweight="bold", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97))
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print(T.pivot_table(index=["H", "client", "m"], columns="scenario", values="test_mae").round(3).to_string())
print("saved ->", f"{OUT}.png/.csv")
