"""SC3 vs SC4 at 1 h: zoomed time series where the SC3 and SC4 forecasts differ
most (14 Jan 18:00 - 16 Jan 12:00, mid-January pollution episode). Lines: observed, FedProx (mu = 0.1) with the most
correlated partner group (SC3, m = 1), FedProx with the nearest partner group (SC4, m = 1). Groups with a visible gap
(Eastern is identical: same partner in both). Panel title: MAE of each over the zoom window. y-axis fitted to the window.
Data: window_fl_vs_local_h1_{SC3,SC4}_bma_m1_0114-0118.csv (seed-mean forecasts). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_zoom_h1.py 2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_zoom_h1_bma.log
-> sc3_sc4_new_compare/sc3_vs_sc4_zoom_h1_bma.png
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

P = Path(__file__).resolve().parent
_p = argparse.ArgumentParser()
_p.add_argument("--start", default="2026-01-14 00:00"); _p.add_argument("--end", default="2026-01-18 23:00")
_p.add_argument("--groups", default="Central Bangkok,Eastern Bangkok,Northern Bangkok,Northern Thonburi,Southern Bangkok,Southern Thonburi")
_p.add_argument("--ylim", default="", help="same y-axis for all panels, e.g. '20,120'")
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
_p.add_argument("--client", default="bma", choices=("bma", "openaq"))
_p.add_argument("--legend", default="inside", choices=("inside", "bottom"), help="inside = one stacked legend per panel, upper right")
_p.add_argument("--method", default="fedprox", choices=("fedprox", "local"))
a = _p.parse_args()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 25})
FS = 25                                             # all text Times New Roman 22
A = pd.read_csv(P / f"window_fl_vs_local_h{a.horizon}_SC3_{a.client}_m1_0114-0118.csv", parse_dates=["time"])
B = pd.read_csv(P / f"window_fl_vs_local_h{a.horizon}_SC4_{a.client}_m1_0114-0118.csv", parse_dates=["time"])
M = A.merge(B, on=["time", "group"], suffixes=("_3", "_4"))
M = M[(M.time >= pd.Timestamp(a.start)) & (M.time <= pd.Timestamp(a.end))]
G = a.groups.split(",")
_short = lambda x: x.replace(" Bangkok", "").replace("Northern Thonburi", "N. Thonburi").replace("Southern Thonburi", "S. Thonburi")
_p3 = pd.read_csv(P.parent / "sc3_new/partner_groups_by_m.csv").query("m == 1 and client == @a.client").set_index("group").groups_averaged
_p4 = pd.read_csv(P.parent / "sc4_new/partner_groups_by_m.csv").query("m == 1").set_index("group").groups_averaged
SAME = {g for g in G if _p3[_short(g)] == _p4[_short(g)]}
SAME &= {"Eastern Bangkok"}                       # note shown for Eastern only
print("same m = 1 partner in SC3 and SC4:", SAME)
MU, M1 = "0.1", 1
CL = {"bma": "BMA", "openaq": "OpenAQ"}[a.client]
LAB = f"FedProx ($\\mu$ = {MU})" if a.method == "fedprox" else "Local"
nr = (len(G) + 1) // 2
fig, axes = plt.subplots(nr, 2, figsize=(26, 8.2 * nr), facecolor="white")
for ax, g in zip(axes.flat, G):
    d = M[M.group == g]
    o, f3, f4 = d.observed_3, d[f"{a.method}_3"], d[f"{a.method}_4"]
    e3, e4 = (f3 - o).abs().mean(), (f4 - o).abs().mean()
    ax.plot(d.time, o, color="black", lw=2.4, label="Observed", zorder=3)
    ax.plot(d.time, f3, color="#2E75B6", lw=2.2, marker="o", ms=4, label="SC3 (correlated group)", zorder=2)
    ax.plot(d.time, f4, color="#E8822D", lw=2.2, marker="s", ms=4, ls="--", label="SC4 (nearest group)", zorder=2)
    lo, hi = np.nanmin(np.r_[o, f3, f4]), np.nanmax(np.r_[o, f3, f4])
    if a.ylim:
        ax.set_ylim(*map(float, a.ylim.split(",")))
    else:
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo))
    same = g in SAME                                    # same m = 1 partner in SC3 and SC4 (partner tables)
    ax.set_title(f"{CL}, {g}, FedProx ($\\mu$ = {MU}), m = {M1}\nMAE SC3 {e3:.2f}, SC4 {e4:.2f} $\\mu$g/m$^3$"
                 + (" (same partner)" if same else ""), fontsize=FS, fontweight="bold")
    ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=FS); ax.tick_params(labelsize=FS); ax.grid(alpha=0.3)
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))   # date only
    if a.legend == "inside":                       # Observed / SC3 / SC4 stacked, upper right
        ax.legend(loc="upper right", ncol=1, prop={"size": FS, "weight": "bold"}, frameon=False, handlelength=2.5,
                  borderaxespad=0.3, labelspacing=0.25)
    print(f"{g:18s}: {a.start}..{a.end} MAE SC3 {e3:.3f} SC4 {e4:.3f}; max |SC3-SC4| {float((f3 - f4).abs().max()):.1f}")
fig.suptitle(f"{CL}, {a.horizon}-hour horizon, {LAB}, m = 1: most correlated (SC3) vs nearest (SC4) partner group\n"
             f"{pd.Timestamp(a.start):%d}–{pd.Timestamp(a.end):%d %b %Y}, forecast = mean over 4 seeds",
             fontsize=FS, fontweight="bold", y=0.998)
if a.legend == "bottom":
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, prop={"size": FS, "weight": "bold"}, frameon=False, bbox_to_anchor=(0.5, 0.0),   # bottom
               handlelength=3, markerscale=1.6)
fig.tight_layout(rect=(0, 0.035 if a.legend == "bottom" else 0, 1, 0.975), h_pad=1.8, w_pad=2.0)
OUT = P / f"sc3_vs_sc4_zoom_h{a.horizon}_{a.client}{'' if a.method == 'fedprox' else '_local'}.png"
fig.savefig(OUT, dpi=200, facecolor="white")      # PNG only
print("saved ->", OUT)
