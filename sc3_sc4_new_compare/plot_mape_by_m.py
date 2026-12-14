"""Test MAPE (%) against m = 0..5. Group level, mean over the 6 district groups ('ALL 6'), mean over 4 seeds.
Lines: Local and FL (FedProx with the mu taken from SC2: 0.01 at 1 h / 6 h, 0.1 at 24 h -- not claimed optimal here) for
SC3 (correlation-ranked partners) and SC4 (distance-ranked). m = 0 (no partner groups) is one set of runs shared by SC3
and SC4 (ASUS). Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h, ONE y-axis for all panels.
Also printed: federation benefit (Local - FL, same m) and partner benefit (m = 0 - mean of m = 1..5, same method), in
MAPE percentage points. Results CSVs only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_mape_by_m.py 2>&1 | tee sc3_sc4_new_compare/mape_by_m.log
-> sc3_sc4_new_compare/mape_by_m.{png,csv}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent.parent
HS = (1, 6, 24)
MU = {1: "FedProx 0.01", 6: "FedProx 0.01", 24: "FedProx 0.1"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
A = lambda R: R[(R.group == "ALL 6") & (R.m <= 5)]
D = {"SC3": pd.concat([A(M0), A(R3)]), "SC4": pd.concat([A(M0), A(R4)])}
STY = {"SC3": "#2a78d6", "SC4": "#e8822d"}
x = np.arange(6)
rows, V = [], {}
for sc in ("SC3", "SC4"):
    for h in HS:
        for org in ("bma", "openaq"):
            d = D[sc][(D[sc].horizon_h == h) & (D[sc].client == org)].pivot_table(index="m", columns="method",
                                                                                  values="test_mape").reindex(x)
            assert d.notna().all().all(), (sc, h, org)
            V[sc, h, org] = d
            rows += [{"scenario": sc, "horizon_h": h, "client": org, "method": meth, "m": int(m), "mape_pct": round(float(d.loc[m, meth]), 3)}
                     for meth in ("Local", MU[h]) for m in x]
top = np.ceil(max(max(v[["Local", MU[h]]].values.max() for (s, h, o), v in V.items() if True), 5) / 5) * 5 + 2

fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="white", sharey=True)
for j, h in enumerate(HS):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        for sc in ("SC3", "SC4"):
            d = V[sc, h, org]
            ax.plot(x, d[MU[h]].values, color=STY[sc], ls="-", marker="o", ms=9, lw=2.6, zorder=3)
            ax.plot(x, d["Local"].values, color=STY[sc], ls="--", marker="s", ms=8, lw=2.2, alpha=0.85, zorder=2)
        for meth, dy in ((MU[h], -14), ("Local", 10)):          # value at m = 0 (shared by SC3 and SC4)
            v0 = V["SC3", h, org].loc[0, meth]
            ax.annotate(f"{v0:.1f} %", (0, v0), xytext=(-6, dy), textcoords="offset points", ha="right", fontsize=12,
                        color="#333333")
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.6, 5.3); ax.set_ylim(0, top)
        ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
        ax.set_title(f"{title}, {h}-hour horizon (FL = {MU[h].replace('FedProx ', 'FedProx $\\mu$=')})", fontsize=17,
                     fontweight="bold")
        if j == 0:
            ax.set_ylabel("Test MAPE (%)", fontsize=15)
fig.legend(handles=[Line2D([], [], color=STY["SC3"], marker="o", ms=9, lw=2.6, label="SC3 (correlation) FL"),
                    Line2D([], [], color=STY["SC4"], marker="o", ms=9, lw=2.6, label="SC4 (distance) FL"),
                    Line2D([], [], color=STY["SC3"], ls="--", marker="s", ms=8, lw=2.2, label="SC3 Local"),
                    Line2D([], [], color=STY["SC4"], ls="--", marker="s", ms=8, lw=2.2, label="SC4 Local")],
           loc="upper center", ncol=4, fontsize=15, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Test MAPE (error as % of observed PM$_{2.5}$) against the number of partner groups m, mean over the 6 "
             "district groups and 4 seeds", fontsize=18, fontweight="bold", y=0.995)
fig.text(0.5, 0.006, "m = number of other groups whose average PM$_{2.5}$ is added; m = 0 (no partners) is the same run for "
         "SC3 and SC4. FL = FedProx with $\\mu$ taken from SC2.", ha="center", fontsize=13, style="italic")
fig.tight_layout(rect=(0, 0.025, 1, 0.925), h_pad=2.0)
OUT = P / "sc3_sc4_new_compare" / "mape_by_m"
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)

print("MAPE (%), mean of 6 groups. Federation benefit = Local - FL (same m, mean of m 1..5); partner benefit = m0 - mean(m1..5)")
for sc in ("SC3", "SC4"):
    for org in ("bma", "openaq"):
        for h in HS:
            d = V[sc, h, org]; L, F = d["Local"], d[MU[h]]
            print(f"{sc} {org:6s} {h:2d} h: Local m0 {L[0]:5.1f} %, FL m0 {F[0]:5.1f} %, FL m1..5 {F.loc[1:5].mean():5.1f} % | "
                  f"federation {(L - F).loc[1:5].mean():+5.2f} pts | partners: FL {F[0] - F.loc[1:5].mean():+5.2f} pts, "
                  f"Local {L[0] - L.loc[1:5].mean():+5.2f} pts")
print("saved ->", f"{OUT}.png/.csv")
