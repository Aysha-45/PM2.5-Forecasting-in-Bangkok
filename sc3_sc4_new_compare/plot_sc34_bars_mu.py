"""SC3 / SC4 test MSE as bars in the SC1 / SC2 main-figure style: rows = BMA / OpenAQ, columns = 1 / 6 / 24 h; at
each m = 0..5 a Local bar (grey) and a FedProx bar (blue, mu fixed from the SC2 1 h tuning: 0.1). Along m = effect of
partner groups; grey vs blue = effect of federation. Mean over the 6 district groups ('ALL 6') and 4 seeds; m = 0 is one
run shared by SC3 and SC4. Same y-axis for BMA and OpenAQ per horizon. Values on top of each bar. Times New Roman.
No training (gain_vs_local_m0.csv = results CSVs).

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc34_bars_mu.py --scenario SC3 --mu 0.1 \
        2>&1 | tee sc3_sc4_new_compare/SC3_bars_mu0.1_mse.log
-> sc3_sc4_new_compare/{scenario}_bars_mu{mu}_mse.png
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
_p.add_argument("--scenario", default="SC3", choices=("SC3", "SC4"))
_p.add_argument("--mu", default="0.1", choices=("0.01", "0.1", "1.0"))
_p.add_argument("--ytop", default="", help="y-axis top per horizon, e.g. '1=15,6=65,24=120'")
_p.add_argument("--fs", type=float, default=22)
a = _p.parse_args()
FL, FS = f"FedProx {a.mu}", a.fs
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / "sc3_sc4_new_compare/gain_vs_local_m0.csv")
D = D[(D.scenario == a.scenario) & D.method.isin([FL, "Local"])]
YTOP = ({int(k): float(v) for k, v in (x.split("=") for x in a.ytop.split(","))} if a.ytop else
        {h: float(np.ceil(D[D.horizon_h == h].mse.max() * 1.25 / 5) * 5) for h in (1, 6, 24)})
GREY, BLUE = "#a6a6a6", "#2E75B6"
x, bw = np.arange(6), 0.4
fig, axes = plt.subplots(2, 3, figsize=(24, 13), facecolor="white")
for j, h in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax, top = axes[i, j], YTOP[h]
        d = D[(D.client == org) & (D.horizon_h == h)].pivot_table(index="m", columns="method", values="mse").reindex(x)
        for xs, v, col in ((x - bw / 2, d["Local"].values, GREY), (x + bw / 2, d[FL].values, BLUE)):
            ax.bar(xs, v, bw * 0.95, color=col, edgecolor="white", linewidth=0.6, zorder=2)
            for xx, vv in zip(xs, v):
                ax.text(xx, vv + top * 0.012, f"{vv:.2f}", rotation=90, ha="center", va="bottom", fontsize=FS * 0.72,
                        zorder=3)
        ax.set_xticks(x, [f"m={m}" for m in x], fontsize=FS)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{title}, {h}-hour horizon", fontsize=FS, fontweight="bold")
        if j == 0:
            ax.set_ylabel(r"Mean group test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
        print(f"{title:6s} {h:2d} h: Local {' '.join(f'{v:.2f}' for v in d['Local'])} | {FL} {' '.join(f'{v:.2f}' for v in d[FL])}")
fig.legend(handles=[Patch(color=GREY, label="Local"), Patch(color=BLUE, label=f"FedProx (μ = {a.mu})")],
           loc="upper center", ncol=2, fontsize=FS, frameon=False, bbox_to_anchor=(0.5, 1.0))
part = "correlation-ranked" if a.scenario == "SC3" else "distance-ranked"
fig.text(0.5, 0.005, f"{a.scenario}: m = number of other district groups ({part}) whose average PM$_{{2.5}}$ is added; m = 0 = no "
         f"partner groups. FedProx μ = {a.mu} fixed from the SC2 1-hour tuning.\nMean over the 6 district groups and 4 seeds; "
         "y-axis per horizon: " + ", ".join(f"{h} h 0-{t:g}" for h, t in YTOP.items()) + ".", ha="center", fontsize=FS * 0.85,
         style="italic")
fig.tight_layout(rect=(0, 0.06, 1, 0.95), h_pad=1.6, w_pad=1.4)
OUT = P / "sc3_sc4_new_compare" / f"{a.scenario}_bars_mu{a.mu}_mse.png"
fig.savefig(OUT, dpi=220, facecolor="white")          # PNG only
print("saved ->", OUT, "| y-axis", YTOP)
