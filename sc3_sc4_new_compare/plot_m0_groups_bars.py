"""m = 0 (no partner groups; the same runs for SC3 and SC4), group level: test MSE per district group, Local (grey)
vs FedProx (blue, mu fixed from the SC2 1 h tuning: 0.1). Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h; same y-axis for
BMA and OpenAQ per horizon; value on top of each bar. Mean over 4 seeds. Data: sc3_new/sc3_new_m0_h{1,6,24}/logs/
results_sc3_new_m0_h*.csv. No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_m0_groups_bars.py 2>&1 | tee sc3_sc4_new_compare/m0_groups_bars_mu0.1_mse.log
-> sc3_sc4_new_compare/m0_groups_bars_mu0.1_mse.png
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
_p.add_argument("--mu", default="0.1", choices=("0.01", "0.1", "1.0"))
_p.add_argument("--ytop", default="", help="y-axis top per horizon, e.g. '1=25,6=110,24=200'")
_p.add_argument("--fs", type=float, default=22)
_p.add_argument("--m", type=int, default=0, choices=range(6), help="number of partner groups")
_p.add_argument("--scenario", default="SC3", choices=("SC3", "SC4"), help="m >= 1 only (m = 0 is shared)")
a = _p.parse_args()
FL, FS = f"FedProx {a.mu}", a.fs
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
LAB = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
HS = (1, 6, 24)
M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
ALL = pd.concat([M0, R3[R3.m <= 5], R4[R4.m <= 5]])
ALL = ALL[ALL.method.isin(["Local", FL]) & ALL.group.isin(GROUPS)]
SRC = M0 if a.m == 0 else (R3 if a.scenario == "SC3" else R4)
D = SRC[(SRC.m == a.m) & SRC.method.isin(["Local", FL]) & SRC.group.isin(GROUPS)]
assert len(D) == 3 * 2 * 6 * 2, len(D)
YTOP = ({int(k): float(v) for k, v in (x.split("=") for x in a.ytop.split(","))} if a.ytop else    # one y-axis for all m
        {h: float(np.ceil(ALL[ALL.horizon_h == h].test_mse.max() * 1.15 / 5) * 5) for h in HS})
GREY, BLUE = "#a6a6a6", "#2E75B6"
x, bw = np.arange(6), 0.4
fig, axes = plt.subplots(2, 3, figsize=(24, 13.5), facecolor="white")
for j, h in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax, top = axes[i, j], YTOP[h]
        d = D[(D.client == org) & (D.horizon_h == h)].pivot_table(index="group", columns="method", values="test_mse").reindex(GROUPS)
        for xs, v, col in ((x - bw / 2, d["Local"].values, GREY), (x + bw / 2, d[FL].values, BLUE)):
            ax.bar(xs, v, bw * 0.95, color=col, edgecolor="white", linewidth=0.6, zorder=2)
            for xx, vv in zip(xs, v):
                ax.text(xx, vv + top * 0.012, f"{vv:.2f}", rotation=90, ha="center", va="bottom", fontsize=FS * 0.72, zorder=3)
        n = int((d[FL] < d["Local"]).sum())
        ax.set_xticks(x, LAB, fontsize=FS * 0.82, rotation=25, ha="right")
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{title}, {h}-hour horizon (FedProx lower in {n}/6)", fontsize=FS, fontweight="bold")
        if j == 0:
            ax.set_ylabel(r"Group test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
        print(f"{title:6s} {h:2d} h: " + " | ".join(f"{l} L {d.loc[g, 'Local']:.2f} F {d.loc[g, FL]:.2f}" for g, l in zip(GROUPS, LAB))
              + f" | FedProx lower in {n}/6")
fig.legend(handles=[Patch(color=GREY, label="Local"), Patch(color=BLUE, label=f"FedProx (μ = {a.mu})")],
           loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
part = "correlation-ranked" if a.scenario == "SC3" else "distance-ranked"
MTXT = ("m = 0: no partner groups (the same runs for SC3 and SC4)." if a.m == 0 else
        f"{a.scenario}, m = {a.m}: average PM$_{{2.5}}$ of the {a.m} {part} other district group{'s' if a.m > 1 else ''} added.")
fig.text(0.5, 0.005, MTXT + f" FedProx μ = {a.mu} fixed from the SC2 1-hour "
         "tuning. Mean over 4 seeds;\ny-axis per horizon: " + ", ".join(f"{h} h 0-{t:g}" for h, t in YTOP.items()) + ".",
         ha="center", fontsize=FS * 0.85, style="italic")
fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=1.6, w_pad=1.4)
OUT = P / "sc3_sc4_new_compare" / (f"m0_groups_bars_mu{a.mu}_mse.png" if a.m == 0 else f"{a.scenario}_m{a.m}_groups_bars_mu{a.mu}_mse.png")
fig.savefig(OUT, dpi=220, facecolor="white")          # PNG only
print("saved ->", OUT, "| y-axis", YTOP)
