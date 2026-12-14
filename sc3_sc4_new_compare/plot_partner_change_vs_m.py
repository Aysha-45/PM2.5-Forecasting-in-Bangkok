"""Partner effect vs m as a line plot. y = % change of the 6-group mean test MSE
compared with m = 0 (no partner), same method (default FedProx mu = 0.1); x = m = 0..5 (m = 0 is 0 by definition).
Lines: SC3 (most correlated) and SC4 (nearest). Panels: BMA / OpenAQ (rows) x 1 / 6 / 24 h (columns).
Data: thesis/table_sc3_sc4_all_m_groupmean.csv (each group: mean over 4 seeds). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_partner_change_vs_m.py 2>&1 | tee sc3_sc4_new_compare/partner_change_vs_m_FedProx.log
-> sc3_sc4_new_compare/partner_change_vs_m_{method}.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--method", default="FedProx", choices=("FedProx", "Local", "both"))
_p.add_argument("--fs", type=float, default=25)
_p.add_argument("--ylim_h", default="", help="y-axis +/- per horizon, e.g. '1=30,6=10,24=3'")
_p.add_argument("--ylim", type=float, default=0, help="same y-axis +/- this value in every panel, e.g. 30; 0 = per panel")
a = _p.parse_args()
FS = a.fs
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_groupmean.csv")
ST = {"SC3": dict(color="#2E75B6", marker="o", ls="-", label="SC3 (most correlated groups)"),
      "SC4": dict(color="#E8822D", marker="s", ls="--", label="SC4 (nearest groups)")}
fig, axes = plt.subplots(2, 3, figsize=(30, 15), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        ax = axes[i, j]; d = T[(T.client == org) & (T.horizon_h == H)].set_index("m").sort_index()
        ax.axhline(0, color="black", lw=1.3, zorder=1)
        allv = []
        for meth in (("FedProx", "Local") if a.method == "both" else (a.method,)):
            thin = a.method == "both" and meth == "Local"      # Local: thinner, lighter, hollow markers
            for sc, kw in ST.items():
                v = d[f"{sc}_{meth}_mse"]; r = 100 * (v - v[0]) / v[0]; allv += list(r.values)
                k2 = dict(kw); k2["label"] = (f"{'Local' if thin else 'FedProx'}, " if a.method == "both" else "") + kw["label"]
                if thin:
                    k2.update(alpha=0.55, mfc="white", ls=":" if sc == "SC3" else "-.")
                ax.plot(r.index, r.values, lw=2 if thin else 3, ms=9 if thin else 11, zorder=2 if thin else 3, **k2)
                print(f"{cl:6s} {H:2d} h {sc} {meth}: " + "  ".join(f"m{m} {r[m]:+.1f}%" for m in r.index))
        lim = max(3.0, float(np.ceil(max(abs(min(allv)), abs(max(allv))) * 1.25)))
        if a.ylim:
            lim = a.ylim
        if a.ylim_h:
            lim = {int(k): float(v) for k, v in (x.split("=") for x in a.ylim_h.split(","))}[H]
        ax.set_ylim(-lim, lim)
        ax.axhspan(-lim, 0, color="#2E75B6", alpha=0.05, zorder=0)
        ax.set_xticks(range(6), [f"m={m}" for m in range(6)], fontsize=FS * 0.85)
        ax.tick_params(axis="y", labelsize=FS * 0.85); ax.grid(alpha=0.3, zorder=0)
        ax.set_title(f"{cl}, {H}-hour horizon", fontsize=FS, fontweight="bold")
        if j == 0:
            ax.set_ylabel("MSE change vs m = 0 (%)", fontsize=FS * 0.85)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4 if a.method == "both" else 2, prop={"size": FS * (0.8 if a.method == "both" else 1), "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 1.0))
meth = {"FedProx": "FedProx ($\\mu$ = 0.1)", "Local": "Local", "both": "FedProx ($\\mu$ = 0.1, bold) and Local (thin, each vs its own m = 0)"}[a.method]
fig.text(0.5, 0.005, f"{meth}. Change in test MSE compared with no partner group (m = 0), 6-group mean (each group: mean over 4 seeds); "
         "below 0 (shaded) = lower error than m = 0.", ha="center", fontsize=FS * 0.75, style="italic")
fig.tight_layout(rect=(0.015, 0.04, 1, 0.93), h_pad=2.0, w_pad=1.5)   # left margin: keep y-label visible
OUT = P / "sc3_sc4_new_compare" / (f"partner_change_vs_m_{a.method}" + (f"_y{a.ylim:g}" if a.ylim else "") + ("_y" + a.ylim_h.replace("=", "-").replace(",", "_") if a.ylim_h else "") + ".png")
fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
print("saved ->", OUT)
