"""Per-group version of partner_change_vs_m: SC3, FedProx (mu = 0.1); one line per zone group = % change of the
group's test MSE at m compared with m = 0. Rows BMA / OpenAQ, columns 1 / 6 / 24 h; y-axis +/- 30 (values beyond shown
at the edge). Data: thesis/table_sc3_sc4_all_m_per_group.csv (4-seed mean). No training.
-> sc3_sc4_new_compare/partner_change_vs_m_groups_{scenario}.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser(); _p.add_argument("--scenario", default="SC3"); _p.add_argument("--ylim", type=float, default=30); _p.add_argument("--fs", type=float, default=0, help="one size for all text")
a = _p.parse_args(); FS = a.fs or 22
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})
GC = {"Central Bangkok": ("Central", "#1f77b4"), "Eastern Bangkok": ("Eastern", "#d62728"), "Northern Bangkok": ("Northern", "#9467bd"),
      "Northern Thonburi": ("N. Thonburi", "#17becf"), "Southern Bangkok": ("Southern", "#ff7f0e"), "Southern Thonburi": ("S. Thonburi", "#bcbd22")}
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
T = T[(T.scenario == a.scenario) & (T.method == "FedProx 0.1")]
fig, axes = plt.subplots(2, 3, figsize=(30, 15), facecolor="white")
for i, (org, cl) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    for j, H in enumerate((1, 6, 24)):
        ax = axes[i, j]; ax.axhline(0, color="black", lw=1.5); L = a.ylim
        ax.axhspan(-L, 0, color="#2E75B6", alpha=0.05)
        d = T[(T.client == org) & (T.horizon_h == H)].pivot_table(index="m", columns="group", values="test_mse")
        for g, (lab, col) in GC.items():
            r = 100 * (d[g] - d[g][0]) / d[g][0]
            print(f"{a.scenario} {org} {H}h {lab:12s}", " ".join(f"{v:+6.1f}" for v in r.values))
            ax.plot(r.index, r.clip(-L, L).values, marker="o", lw=2.5, ms=9, color=col, label=lab)
        ax.set_ylim(-L * 1.03, L * 1.03); ax.set_xticks(range(6), [f"m={m}" for m in range(6)], fontsize=(FS if a.fs else FS * 0.85))
        ax.tick_params(axis="y", labelsize=(FS if a.fs else FS * 0.85)); ax.grid(alpha=0.3)
        ax.set_title(f"{cl}, {H}-hour horizon", fontsize=FS, fontweight="bold")
        if j == 0: ax.set_ylabel("FedProx MSE change vs m = 0 (%)\n(below 0 = lower error)", fontsize=(FS if a.fs else FS * 0.85))
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=6, prop={"size": (FS if a.fs else FS * 0.9), "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 1.0))
part = "most correlated" if a.scenario == "SC3" else "nearest"
fig.text(0.5, 0.005, f"{a.scenario} ({part} partner groups), FedProx ($\\mu$ = 0.1). Each line = one zone group; mean over 4 seeds; values beyond $\\pm$" + f"{a.ylim:g} % drawn at the edge.",
         ha="center", fontsize=(FS if a.fs else FS * 0.72), style="italic")
fig.tight_layout(rect=(0.015, 0.04, 1, 0.93), h_pad=2.0, w_pad=1.5)
OUT = P / "sc3_sc4_new_compare" / (f"partner_change_vs_m_groups_{a.scenario}" + (f"_fs{a.fs:g}" if a.fs else "") + ".png")
fig.savefig(OUT, dpi=200, facecolor="white"); print("saved ->", OUT)
