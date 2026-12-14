"""PM2.5 vs wind, training period (Sep 2024 - Mar 2025), BMA and OpenAQ, all 50 zones pooled.
(a) mean PM2.5 by wind-speed level (fixed bins, m/s); (b) mean PM2.5 by hour of day; (c) mean wind speed by hour of day
(own panel under (b), shared x: no second y-axis). Data = training-ready arrays scenario-2/sc2_fixed_test/prepared/
{org}_data.npz (raw units, 12 h stuck filter; observed counts = thesis). Every text size 18. No training.

    cd <project> && python3 -u scenario-2/plot_pm25_wind.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/pm25_wind_train.log
-> scenario-2/sc2_fixed_test/plots/pm25_wind_train.{png,csv}
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = "scenario-2/sc2_fixed_test/prepared"
OUT = "scenario-2/sc2_fixed_test/plots/pm25_wind_train"
A, B = "2024-09-01", "2025-04-01"
COL = {"bma": "#00628f", "openaq": "#d42b20"}            # as plot_sc2_zone_wins.py
NAME = {"bma": "BMA", "openaq": "OpenAQ"}
BINS = [0, 0.25, 0.5, 1, 2, np.inf]
BLAB = ["< 0.25", "0.25-0.5", "0.5-1", "1-2", "> 2"]
FS = 18
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

D = {}
for org in NAME:
    z = np.load(f"{P}/{org}_data.npz"); t = pd.to_datetime(pd.read_csv(f"{P}/{org}_timestamps.csv").iloc[:, 0])
    F = [str(f) for f in z["features"]]; X = np.where(z["mask"].astype(bool), z["data"], np.nan)
    keep = ((t >= A) & (t < B)).values
    X, tt = X[keep], t[keep].values
    d = pd.DataFrame({"PM2.5": X[:, :, F.index("PM2.5")].ravel(), "WS": X[:, :, F.index("WS")].ravel(),
                      "hour": np.repeat(pd.DatetimeIndex(tt).hour.values, X.shape[1])}).dropna()
    D[org] = d
    print(f"{NAME[org]}: {len(d):,} zone-hours with PM2.5 and WS")

rows = []
fig = plt.figure(figsize=(14, 6.2), facecolor="white")
gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.15], height_ratios=[2.1, 1], wspace=0.28, hspace=0.12)
ax = fig.add_subplot(gs[:, 0])
w = 0.38
for i, org in enumerate(NAME):
    d = D[org]; g = d.groupby(pd.cut(d.WS, BINS, right=False, labels=BLAB), observed=False)["PM2.5"].agg(["mean", "size"])
    x = np.arange(len(BLAB)) + (i - 0.5) * w
    bars = ax.bar(x, g["mean"], w, color=COL[org], edgecolor="white", linewidth=0.8, label=NAME[org], zorder=2)
    for b, v in zip(bars, g["mean"]):
        ax.annotate(f"{v:.1f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, -6), textcoords="offset points",
                    ha="center", va="top", rotation=90, color="white", fontsize=FS - 2, zorder=3)
    print(f"{NAME[org]} by WS bin: " + " | ".join(f"{k} {m:.1f} (n {n:,})" for k, (m, n) in g.iterrows()))
    rows += [{"panel": "ws_bin", "client": NAME[org], "x": k, "pm25": round(m, 3), "n": int(n)} for k, (m, n) in g.iterrows()]
ax.set_xticks(range(len(BLAB)), BLAB, fontsize=FS)
ax.set_xlabel("Wind speed (m/s)", fontsize=FS)
ax.set_ylabel(r"Mean PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=FS)
ax.set_ylim(0, max(r["pm25"] for r in rows) * 1.22); ax.tick_params(axis="y", labelsize=FS)
ax.set_title("(a) PM$_{2.5}$ by wind speed", fontsize=FS)
ax.legend(fontsize=FS, loc="upper right", framealpha=0.95)
ax.grid(axis="y", color="#e0e0e0", lw=0.6, zorder=0); ax.set_axisbelow(True)

ax1, ax2 = fig.add_subplot(gs[0, 1]), None
ax2 = fig.add_subplot(gs[1, 1], sharex=ax1)
for org in NAME:
    h = D[org].groupby("hour")[["PM2.5", "WS"]].mean()
    ax1.plot(h.index, h["PM2.5"], color=COL[org], lw=2.2, marker="o", ms=4, label=NAME[org])
    ax2.plot(h.index, h["WS"], color=COL[org], lw=2.2, marker="o", ms=4)
    print(f"{NAME[org]} diurnal: PM2.5 max {h['PM2.5'].idxmax():02d} h {h['PM2.5'].max():.1f}, min {h['PM2.5'].idxmin():02d} h "
          f"{h['PM2.5'].min():.1f} | WS min {h.WS.idxmin():02d} h {h.WS.min():.2f}, max {h.WS.idxmax():02d} h {h.WS.max():.2f}")
    rows += [{"panel": "hour", "client": NAME[org], "x": int(k), "pm25": round(r["PM2.5"], 3), "ws": round(r.WS, 3)}
             for k, r in h.iterrows()]
for a in (ax1, ax2):
    for lo, hi in ((7, 9), (17, 19)):
        a.axvspan(lo, hi, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
    a.grid(axis="y", color="#e0e0e0", lw=0.6, zorder=0); a.set_axisbelow(True)
    a.tick_params(labelsize=FS)
ax1.set_title("(b) PM$_{2.5}$ and wind speed by hour of day", fontsize=FS)
ax1.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=FS)
ax1.legend(fontsize=FS, loc="lower left", framealpha=0.95)
ax1.tick_params(labelbottom=False)
ax2.set_ylabel("WS (m/s)", fontsize=FS)
ax2.set_xlabel("Hour of day (grey: 07-09 h and 17-19 h)", fontsize=FS)
ax2.set_xticks(range(0, 24, 3)); ax2.set_xlim(-0.5, 23.5)
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", f"{OUT}.png/.csv")
