"""why FedProx helps OpenAQ least at 6 h. No training, reads data only.
(a) Correlation between PM2.5 now and H hours later (lag 1..24 h), median over 50 zones (band = middle 50 % of zones),
    BMA vs OpenAQ, test period Jan-Mar 2026.
(b) OpenAQ 6 h: each dot = one zone; x = mean |PM2.5(t+6) - PM2.5(t)|, y = MSE reduction by FedProx (mu = 0.1) vs Local.

    cd <project> && python3 -u scenario-2/plot_sc2_pattern_backup.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_pattern_backup.log
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path("sc3_new/data/prepared")
F = Path("scenario-2/sc2_fixed_test/plots")
T0, T1 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")
FS = 25
COL = {"bma": "#1F5FA8", "openaq": "#C0504D"}
NAME = {"bma": "BMA", "openaq": "OpenAQ"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def load(org):
    d = np.load(P / f"{org}_data.npz", allow_pickle=True)
    ts = pd.to_datetime(pd.read_csv(P / f"{org}_timestamps.csv").iloc[:, 0])
    x = d["data"][..., 0].astype(float)
    x[d["mask"][..., 0] == 0] = np.nan
    sel = ((ts >= T0) & (ts < T1)).values
    return x[sel], [str(s) for s in d["stations"]]


def lag_corr(s, H):
    a, b = s[:-H], s[H:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


LAGS = np.arange(1, 25)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 10), facecolor="white")
for org in ("bma", "openaq"):
    x, zones = load(org)
    R = np.array([[lag_corr(x[:, k], H) for H in LAGS] for k in range(x.shape[1])])
    med, q1, q3 = np.median(R, 0), np.percentile(R, 25, 0), np.percentile(R, 75, 0)
    ax1.fill_between(LAGS, q1, q3, color=COL[org], alpha=0.15, lw=0)
    ax1.plot(LAGS, med, color=COL[org], lw=3, label=NAME[org])
    for H in (1, 6, 24):
        v = med[H - 1]
        ax1.plot(H, v, "o", ms=11, color=COL[org], mec="white", mew=2, zorder=4)
        ax1.annotate(f"{v:.2f}", (H, v), xytext=(10, 12) if org == "openaq" else {1: (14, 4), 6: (-58, -34), 24: (10, -30)}[H], textcoords="offset points",
                     fontsize=FS - 2, color="#222222")
    print(org, "median lag corr 1/6/24 h:", [round(med[H - 1], 2) for H in (1, 6, 24)])
for H in (1, 6, 24):
    ax1.axvline(H, color="#999999", lw=1, ls=":", zorder=0)
ax1.set_xticks([1, 6, 12, 18, 24])
ax1.set_xlabel("Hours ahead (H)", fontsize=FS)
ax1.set_ylabel("Autocorrelation of PM$_{2.5}$\n(now vs H hours later)", fontsize=FS)
ax1.set_ylim(0, 1.05)
ax1.set_title("(a) How fast PM$_{2.5}$ changes", fontsize=FS, fontweight="bold")
ax1.legend(fontsize=FS, frameon=False, loc="lower left")
ax1.tick_params(labelsize=FS); ax1.grid(alpha=0.3)

# (b) OpenAQ 6 h per zone
x, zones = load("openaq")
chg = {}
for k, z in enumerate(zones):
    a, b = x[:-6, k], x[6:, k]
    ok = ~np.isnan(a) & ~np.isnan(b)
    chg[z] = np.mean(np.abs(b[ok] - a[ok]))
G = pd.read_csv(F / "sc2_zone_win_map_mu0.1_circles.csv")
d = G[(G.client == "openaq") & (G.horizon_h == 6)].copy()
d["chg"] = d.zone.map(chg)
assert d.chg.notna().all() and len(d) == 50
up = d.pct > 0
ax2.axhline(0, color="black", lw=1.3, zorder=1)
ax2.scatter(d.chg[~up], d.pct.clip(lower=-60)[~up], s=130, color="#a6a6a6", edgecolor="#555555", zorder=2,
            label=f"Local better ({int((~up).sum())})")
ax2.scatter(d.chg[up], d.pct[up], s=130, color="#2E9E4F", edgecolor="#1a1a1a", zorder=3,
            label=f"FedProx better ({int(up.sum())})")
ax2.set_xscale("log")
ax2.set_xticks([2, 5, 10, 20]); ax2.set_xticklabels(["2", "5", "10", "20"])
ax2.set_xlabel("Mean 6-hour change of PM$_{2.5}$ in the zone ($\\mu$g/m$^3$, log scale)", fontsize=FS)
ax2.set_ylabel("MSE reduction by FedProx (%)", fontsize=FS)
ax2.set_ylim(-62, max(45, float(d.pct.max()) * 1.15))
ax2.set_title("(b) OpenAQ, 6-hour horizon, each dot = one zone", fontsize=FS, fontweight="bold")
ax2.legend(fontsize=FS, frameon=False, loc="lower right")
ax2.tick_params(labelsize=FS); ax2.grid(alpha=0.3)
print("OpenAQ 6 h: 6-h change range", round(d.chg.min(), 2), "-", round(d.chg.max(), 2),
      "| wins", int(up.sum()), "| clipped below -60:", int((d.pct < -60).sum()))

fig.text(0.5, 0.01, "Test period Jan–Mar 2026. (a) line = median over 50 zones, band = middle 50 % of zones. "
         "(b) FedProx ($\\mu$ = 0.1), mean over 4 seeds; values below −60 % drawn at −60.",
         ha="center", fontsize=FS - 4, style="italic")
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=3)
OUT = F / "sc2_pattern_backup.png"
fig.savefig(OUT, dpi=200, facecolor="white")   # PNG only
print("saved ->", OUT)
