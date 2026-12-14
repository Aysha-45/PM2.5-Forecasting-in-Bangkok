"""All-scenario summary: % MSE reduction of FL vs Local = (Local - FL)/Local x 100, bars per scenario,
panels BMA / OpenAQ, groups 1 / 6 / 24 h. SC1 FedAvg, SC2 FedProx 0.1 (thesis/table_sc1_sc2.csv); SC3 / SC4 FedProx 0.1
at m = 1, mean over the 6 zone groups (thesis/table_sc3_sc4_all_m_per_group.csv). 4-seed means. Bars below -60 % are
drawn at -60 % with the true value written. Times New Roman 25. No training.
    python3 -u thesis/plot_all_scenarios_gain_bars.py 2>&1 | tee thesis/all_scenarios_gain_bars.log
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent; FS = 25; LO = -60
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix"})
A = pd.read_csv(P / "table_sc1_sc2.csv")
G = pd.read_csv(P / "table_sc3_sc4_all_m_per_group.csv"); G = G[G.m == 1].groupby(["scenario", "client", "horizon_h", "method"]).test_mse.mean()
V = {}
for _, r in A.iterrows():
    V[(r.scenario, r.client, r.horizon_h)] = 100 * (r.Local_mse - r.FL_mse) / r.Local_mse
for sc in ("SC3", "SC4"):
    for c, cl in (("bma", "BMA"), ("openaq", "OpenAQ")):
        for h in (1, 6, 24):
            l, f = G[(sc, c, h, "Local")], G[(sc, c, h, "FedProx 0.1")]; V[(sc, cl, h)] = 100 * (l - f) / l
SC = [("SC1", "SC1 city-wide (FedAvg)", "#7f7f7f"), ("SC2", "SC2 50 zones (FedProx)", "#2E75B6"),
      ("SC3", "SC3 correlated groups (m = 1)", "#2E9E4F"), ("SC4", "SC4 nearest groups (m = 1)", "#E8822D")]
fig, axes = plt.subplots(1, 2, figsize=(26, 10), facecolor="white", sharey=True)
w = 0.2
for ax, cl in zip(axes, ("BMA", "OpenAQ")):
    for k, (sc, lab, col) in enumerate(SC):
        for j, h in enumerate((1, 6, 24)):
            v = V[(sc, cl, h)]; x = j + (k - 1.5) * w; d = max(v, LO)
            ax.bar(x, d, w * 0.92, color=col, edgecolor="white", zorder=2, label=lab if j == 0 else None)
            ax.text(x, d + (2 if d >= 0 else -2), (f"{v:+.0f}" if v >= LO else f"{1 - v / 100:.1f}×\nLocal"), ha="center", va="bottom" if d >= 0 else "top", fontsize=FS * 0.8)
            print(f"{cl:6s} {sc} {h:2d} h: {v:+.1f} %")
    ax.axhline(0, color="black", lw=1.5); ax.set_ylim(LO - 10, 40)
    ax.set_xticks(range(3), ["1-hour", "6-hour", "24-hour"], fontsize=FS); ax.tick_params(axis="y", labelsize=FS)
    ax.set_title(cl, fontsize=FS, fontweight="bold"); ax.grid(axis="y", alpha=0.3, zorder=0)
axes[0].set_ylabel("MSE reduction of FL vs Local (%)", fontsize=FS)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=FS * 0.9, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.text(0.5, 0.01, "Above 0 = FL better. SC3/SC4: mean over 6 zone groups. Mean over 4 seeds. Bar below −60%: FL error shown as a multiple of Local.",
         ha="center", fontsize=FS * 0.8, style="italic")
fig.tight_layout(rect=(0, 0.05, 1, 0.9), w_pad=2)
OUT = P / "all_scenarios_gain_bars.png"; fig.savefig(OUT, dpi=200, facecolor="white"); print("saved ->", OUT)
