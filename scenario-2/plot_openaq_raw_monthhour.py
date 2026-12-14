"""OpenAQ RAW data: hourly mean PM2.5 by month and hour of day, one small heatmap per zone (50), training period
(Sep 2024 - Mar 2025) and test period (Jan - Mar 2026) side by side, one shared colour scale. Grey = no data.
Raw = the current fixed files scenario-2/sc2_fixed_test/raw/openaq/, read with prepare_data.clean_one_file with the
stuck-value filter OFF (stuck_hours=0): only timestamp parsing and duplicate-timestamp removal, no other cleaning.
Dashed lines: 07-09 h and 17-19 h. No training.

    cd <project> && python3 -u scenario-2/plot_openaq_raw_monthhour.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/openaq_raw_monthhour_grid.log
-> scenario-2/sc2_fixed_test/plots/openaq_raw_monthhour_grid.png
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scenario-2")
from prepare_data import clean_one_file

OUT = "scenario-2/sc2_fixed_test/plots/openaq_raw_monthhour_grid"
PERIODS = [("Sep 2024 - Mar 2025", "2024-09-01", "2025-03-31 23:00"),
           ("Jan 2026 - Mar 2026", "2026-01-01", "2026-03-31 23:00")]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

NAMES = ["Bang Bon", "Bang Khae", "Bang Khen", "Bang Kho Laem", "Bang Khun Thian", "Bang Phlat", "Bang Rak", "Bang Sue",
         "Bangkapi", "Bangkok Noi", "Bangkok Yai", "Bangna", "Bueng Kum", "Chatuchak", "Chom Thong", "Din Daeng",
         "Don Mueang", "Dusit", "Huai Khwang", "Khan Na Yao", "Khlong Sam Wa", "Khlong San", "Khlong Toei", "Lak Si",
         "Lat Krabang", "Lat Phrao", "Minburi", "Nong Chok", "Nong Khaem", "Pathumwan", "Phasi Charoen", "Phaya Thai",
         "Phra Khanong", "Phra Nakhon", "Pom Prap Sattru Phai", "Prawet", "Rat Burana", "Ratchathewi", "Sai Mai",
         "Samphanthawong", "Saphan Sung", "Sathorn", "Suan Luang", "Taling Chan", "Thawi Watthana", "Thonburi",
         "Thung Khru", "Wang Thonglang", "Watthana", "Yan Nawa"]          # display names
KEY = {n.lower().replace(" ", ""): n for n in NAMES}
ALIAS = {"huaikhawng": "huaikhwang"}                                     # file-name spelling (as prepare_data.py)
Z = {}
for f in sorted(glob.glob("scenario-2/sc2_fixed_test/raw/openaq/FIXED_*")):
    k = Path(f).stem.replace("FIXED_", "").replace("_", "").replace(" ", "").lower()
    name = KEY[ALIAS.get(k, k)]
    _, df, _, _, _ = clean_one_file(Path(f), stuck_hours=0)
    Z[name] = df["PM2.5"].astype(float)
names = [n for n in NAMES if n in Z]
assert len(names) == 50, sorted(set(NAMES) - set(Z))

grids, vals = {}, []
for p, (lab, a, b) in enumerate(PERIODS):
    months = pd.period_range(a, b[:10], freq="M")
    for n in names:
        s = Z[n].loc[a:b].dropna()
        g = s.groupby([s.index.to_period("M"), s.index.hour]).mean().unstack()
        g = g.reindex(index=months, columns=range(24))
        grids[(p, n)] = g; vals.append(g.values.ravel())
    s_all = pd.concat([Z[n].loc[a:b] for n in names])
    n_hours = len(pd.date_range(a, b, freq="h"))
    print(f"{lab}: PM2.5 hours with data {s_all.notna().sum():,} of {n_hours * 50:,} ({100 * s_all.notna().sum() / (n_hours * 50):.1f}%)")
v = np.concatenate(vals); vmin, vmax = np.nanpercentile(v, 1), np.nanpercentile(v, 99)
cmap = plt.get_cmap("YlOrRd").copy(); cmap.set_bad("#bdbdbd")

fig = plt.figure(figsize=(22, 13), facecolor="white")
outer = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.025], wspace=0.08)
for p, (lab, a, b) in enumerate(PERIODS):
    inner = outer[p].subgridspec(10, 5, hspace=0.75, wspace=0.18)
    for k, n in enumerate(names):
        ax = fig.add_subplot(inner[k // 5, k % 5]); g = grids[(p, n)]
        im = ax.imshow(np.ma.masked_invalid(g.values), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        for h in (7, 9, 17, 19):
            ax.axvline(h - 0.5, color="white", ls="--", lw=0.6, alpha=0.9)
        ax.set_title(n, fontsize=8.5, pad=2)
        ax.set_yticks(range(len(g.index)), [m.strftime("%b %y") for m in g.index], fontsize=5.5)
        ax.set_xticks([0, 6, 12, 18, 23], ["0", "6", "12", "18", "23"], fontsize=5.5)
        ax.tick_params(length=1.5, pad=1)
    x0 = outer[p].get_position(fig).x0; x1 = outer[p].get_position(fig).x1
    fig.text((x0 + x1) / 2, 0.915, f"OpenAQ hourly mean PM$_{{2.5}}$ by month and hour of day  -  {lab}",
             ha="center", fontsize=13)
    fig.text((x0 + x1) / 2, 0.075, "Hour of day", ha="center", fontsize=11)
cax = fig.add_subplot(outer[2])
cb = fig.colorbar(im, cax=cax); cb.set_label(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=11); cb.ax.tick_params(labelsize=9)
fig.text(0.5, 0.045, "Grey = no data.   Dashed lines: 07-09 h and 17-19 h.", ha="center", fontsize=10)
fig.savefig(f"{OUT}.png", dpi=200, bbox_inches="tight", facecolor="white")   # PNG only
print(f"colour scale {vmin:.1f} - {vmax:.1f} ug/m3 (1st-99th percentile of cell means, both periods)")
print("saved ->", OUT + ".png")
