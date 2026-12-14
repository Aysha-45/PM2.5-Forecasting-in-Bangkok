"""Daily mean wind speed (x) vs daily mean PM2.5 (y), training period (Sep 2024 - Mar 2025), one panel per client.
Daily mean = mean over the 50 zones of the hours that have both PM2.5 and WS, then over the day. Linear fit + Spearman
rho. Data = training-ready arrays scenario-2/sc2_fixed_test/prepared/{org}_data.npz (raw units, 12 h stuck filter;
observed counts = thesis). Every text size 18. No training.

    cd <project> && python3 -u scenario-2/plot_pm25_vs_wind_daily.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/pm25_vs_wind_daily.log
-> scenario-2/sc2_fixed_test/plots/pm25_vs_wind_daily.{png,csv}
"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = "scenario-2/sc2_fixed_test/prepared"
OUT = "scenario-2/sc2_fixed_test/plots/pm25_vs_wind_daily"
A, B = "2024-09-01", "2025-04-01"
COL = {"bma": "#00628f", "openaq": "#d42b20"}            # as plot_sc2_zone_wins.py
NAME = {"bma": "BMA", "openaq": "OpenAQ"}
FS = 18
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

DAY = {}
for org in NAME:
    z = np.load(f"{P}/{org}_data.npz"); t = pd.to_datetime(pd.read_csv(f"{P}/{org}_timestamps.csv").iloc[:, 0])
    F = [str(f) for f in z["features"]]; X = np.where(z["mask"].astype(bool), z["data"], np.nan)
    k = ((t >= A) & (t < B)).values; X, tt = X[k], t[k]
    pm = pd.DataFrame(X[:, :, F.index("PM2.5")], index=tt); ws = pd.DataFrame(X[:, :, F.index("WS")], index=tt)
    ok = pm.notna() & ws.notna()
    h = pd.DataFrame({"pm25": pm.where(ok).mean(axis=1), "ws": ws.where(ok).mean(axis=1)})
    DAY[org] = h.resample("D").mean().dropna()

rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), facecolor="white", sharey=True)
for ax, org in zip(axes, NAME):
    d = DAY[org]; rho = d.pm25.corr(d.ws, method="spearman")
    b, a = np.polyfit(d.ws, d.pm25, 1)
    ax.scatter(d.ws, d.pm25, s=36, color=COL[org], alpha=0.6, edgecolor="white", linewidth=0.5, zorder=2)
    xs = np.linspace(d.ws.min(), d.ws.max(), 50)
    ax.plot(xs, a + b * xs, color="black", lw=2.2, ls="--", zorder=3, label="Linear fit")
    ax.text(0.97, 0.95, f"Spearman $\\rho$ = {rho:.2f}\n{len(d)} days", transform=ax.transAxes, ha="right", va="top",
            fontsize=FS, bbox=dict(boxstyle="round", fc="white", ec="#bbbbbb", alpha=0.95))
    ax.set_title(NAME[org], fontsize=FS, fontweight="bold")
    ax.set_xlabel("Daily mean wind speed (m/s)", fontsize=FS)
    ax.tick_params(labelsize=FS); ax.grid(color="#e6e6e6", lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.legend(fontsize=FS, loc="upper center", framealpha=0.95)
    lo, hi = d[d.ws <= d.ws.quantile(.2)].pm25.mean(), d[d.ws >= d.ws.quantile(.8)].pm25.mean()
    print(f"{NAME[org]}: {len(d)} days | Spearman {rho:+.3f} | slope {b:+.2f} ug/m3 per m/s | "
          f"calmest 20% of days {lo:.1f} vs windiest 20% {hi:.1f} | WS {d.ws.min():.2f}-{d.ws.max():.2f}")
    rows += [{"client": NAME[org], "date": i.date(), "pm25": round(r.pm25, 3), "ws": round(r.ws, 3)} for i, r in d.iterrows()]
axes[0].set_ylabel(r"Daily mean PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=FS)
fig.tight_layout()
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", f"{OUT}.png/.csv")
