"""RAW hourly data, selected zones: wind speed (x) vs PM2.5 (y), training period (Sep 2024 - Mar 2025).
Rows = zones, columns = BMA / OpenAQ. Points = hourly values; black line = mean PM2.5 per 0.5 m/s wind-speed bin
(bins with >= 30 hours). Raw = files read with prepare_data.clean_one_file with the stuck-value filter OFF
(stuck_hours=0), as plot_openaq_raw_monthhour.py. Zones chosen as clear examples with near-complete data
(per-zone Spearman, all 39 locally available zones: median -0.14 BMA / -0.11 OpenAQ). Every text size 18. No training.

    cd <project> && python3 -u scenario-2/plot_pm25_vs_wind_raw.py [--zone 'Huai Khwang'] 2>&1 | tee scenario-2/sc2_fixed_test/plots/pm25_vs_wind_raw.log
-> scenario-2/sc2_fixed_test/plots/pm25_vs_wind_raw.{png,csv}
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scenario-2")
import prepare_data
prepare_data.log = lambda *a, **k: None
from prepare_data import clean_one_file

OUT = "scenario-2/sc2_fixed_test/plots/pm25_vs_wind_raw"
A, B = "2024-09-01", "2025-03-31 23:00"
ZONES = [("Huai Khwang", "scenario-2/data/bma/Huai Khwang_CLEANED.xlsx", "scenario-2/sc2_fixed_test/raw/openaq/FIXED_Huai_Khawng.xlsx"),
         ("Bangkok Noi", "scenario-2/data/bma/Bangkok Noi_CLEANED.xlsx", "scenario-2/sc2_fixed_test/raw/openaq/FIXED_Bangkok_Noi.xlsx")]
ap = argparse.ArgumentParser()
ap.add_argument("--zone", default=None, help="one zone only, e.g. 'Huai Khwang' -> output file gets that suffix")
args = ap.parse_args()
if args.zone:
    ZONES = [z for z in ZONES if z[0] == args.zone]; assert ZONES, args.zone
    OUT += "_" + args.zone.replace(" ", "").lower()
COL = {"BMA": "#00628f", "OpenAQ": "#d42b20"}            # as plot_sc2_zone_wins.py
FS, XMAX, STEP, NMIN = 18, 6.0, 0.5, 30
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

rows = []
edges = np.arange(0, XMAX + STEP, STEP)
fig, axes = plt.subplots(len(ZONES), 2, figsize=(14, 5.2 * len(ZONES)), facecolor="white", sharex=True, sharey=True, squeeze=False)
for i, (zone, fb, fo) in enumerate(ZONES):
    for j, (org, f) in enumerate((("BMA", fb), ("OpenAQ", fo))):
        ax = axes[i, j]
        d = clean_one_file(Path(f), stuck_hours=0)[1].loc[A:B, ["PM2.5", "WS"]].astype(float).dropna()
        rho = d["PM2.5"].corr(d.WS, method="spearman"); s = d[d.WS <= XMAX]
        ax.scatter(s.WS, s["PM2.5"], s=10, color=COL[org], alpha=0.25, lw=0, zorder=2)
        g = s.groupby(pd.cut(s.WS, edges, include_lowest=True), observed=True)["PM2.5"].agg(["mean", "size"])
        g = g[g["size"] >= NMIN]
        ax.plot([iv.mid for iv in g.index], g["mean"], color="black", lw=2.4, marker="o", ms=6, zorder=3,
                label="Mean PM$_{2.5}$")
        ax.set_title(f"{zone} - {org}", fontsize=FS)
        ax.tick_params(labelsize=FS); ax.grid(color="#e6e6e6", lw=0.6, zorder=0); ax.set_axisbelow(True)
        print(f"{zone} {org}: {len(d):,} h | WS > {XMAX}: {(d.WS > XMAX).sum()} h not shown | Spearman {rho:+.3f} | "
              + " | ".join(f"{iv.mid:.2f} {m:.1f} (n {int(n)})" for iv, (m, n) in g.iterrows()))
        rows += [{"zone": zone, "client": org, "ws_bin": str(iv), "pm25_mean": round(m, 3), "n": int(n)}
                 for iv, (m, n) in g.iterrows()]
axes[0, 0].legend(fontsize=FS, loc="upper right", framealpha=0.95)
for ax in axes[-1]:
    ax.set_xlabel("Wind speed (m/s)", fontsize=FS)
for ax in axes[:, 0]:
    ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=FS)
axes[0, 0].set_xlim(0, XMAX); axes[0, 0].set_ylim(0, None)
fig.tight_layout()
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", f"{OUT}.png/.csv")
