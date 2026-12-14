"""SC3, clear per-m version: one figure per client; rows = m = 0..5, columns = 1 / 6 / 24 h. Each panel = 6 dots
(zone groups, name next to dot); x = Local test MSE of the group, y = MSE reduction of FedProx (mu = 0.1) vs Local (%).
Green = FedProx better, grey = Local better. Same x/y range within a column. Data: thesis/table_sc3_sc4_all_m_per_group.csv.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_group_scatter_by_m.py
-> sc3_sc4_new_compare/group_scatter_by_m_SC3_{bma,openaq}.png
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent.parent
FS = 18
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix"})
SH = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
      "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}
T = pd.read_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv")
T = T[T.scenario == "SC3"].pivot_table(index=["client", "horizon_h", "group", "m"], columns="method", values="test_mse").reset_index()
T["pct"] = 100 * (T["Local"] - T["FedProx 0.1"]) / T["Local"]
for org, cl in (("bma", "BMA"), ("openaq", "OpenAQ")):
    fig, axes = plt.subplots(6, 3, figsize=(22, 30), facecolor="white")
    for j, H in enumerate((1, 6, 24)):
        dh = T[(T.client == org) & (T.horizon_h == H)]
        lim = max(10, float(dh.pct.abs().max()) * 1.25); x0, x1 = dh.Local.min(), dh.Local.max(); pad = (x1 - x0) * 0.15
        for m in range(6):
            ax = axes[m, j]; d = dh[dh.m == m]; ax.axhline(0, color="black", lw=1.2)
            ax.scatter(d.Local, d.pct, s=200, c=["#2E9E4F" if v > 0 else "#a6a6a6" for v in d.pct], edgecolor="#1a1a1a", zorder=3)
            for g, x, y in d[["group", "Local", "pct"]].itertuples(index=False):
                ax.annotate(SH[g], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=FS * 0.65)
            ax.set_xlim(x0 - pad, x1 + pad * 2.5); ax.set_ylim(-lim, lim); ax.grid(alpha=0.3); ax.tick_params(labelsize=FS * 0.8)
            ax.set_title(f"m = {m}, {H}-hour: FedProx better in {int((d.pct > 0).sum())}/6", fontsize=FS * 0.9, fontweight="bold")
            if j == 0: ax.set_ylabel("MSE reduction (%)", fontsize=FS * 0.85)
            if m == 5: ax.set_xlabel(r"Local test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS * 0.85)
    fig.suptitle(f"{cl}, SC3: FedProx ($\\mu$ = 0.1) vs Local per zone group, m = 0-5 (green = FedProx better, grey = Local better)",
                 fontsize=FS * 1.1, fontweight="bold", y=0.997)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.5)
    OUT = P / "sc3_sc4_new_compare" / f"group_scatter_by_m_SC3_{org}.png"
    fig.savefig(OUT, dpi=150, facecolor="white"); print("saved ->", OUT)
