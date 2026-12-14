"""SC2: does a zone's PM2.5 pattern explain where FedProx (mu = 0.1) beats Local? No training, reads data only.

Per zone and client, on the TEST period (Jan-Mar 2026, observed hours only):
  mean, std         PM2.5 level and spread (ug/m3)
  chg_H             mean |PM2.5(t+H) - PM2.5(t)|: how much PM2.5 changes in H hours
  ac_H              autocorrelation at lag H: how well "now" predicts H hours ahead
  sim               correlation of BMA vs OpenAQ PM2.5 in the same zone (same hours)
Gain per zone = (Local MSE - FedProx MSE) / Local MSE * 100, 4-seed mean (sc2_zone_win_map_mu0.1_circles.csv).
Zones are split into 3 equal bins (low / mid / high) of each variable; per bin: FedProx wins and median gain.

    cd <project> && python3 -u scenario-2/sc2_zone_pattern_vs_gain.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_zone_pattern_vs_gain.log
"""
from pathlib import Path
import numpy as np, pandas as pd

P = Path("sc3_new/data/prepared")
F = Path("scenario-2/sc2_fixed_test/plots")
T0, T1 = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")


def load(org):
    d = np.load(P / f"{org}_data.npz", allow_pickle=True)
    ts = pd.to_datetime(pd.read_csv(P / f"{org}_timestamps.csv").iloc[:, 0])
    x = d["data"][..., 0].astype(float)
    x[d["mask"][..., 0] == 0] = np.nan
    sel = ((ts >= T0) & (ts < T1)).values
    return pd.DataFrame(x[sel], columns=[str(s) for s in d["stations"]])


def stats(s, H):
    a, b = s.values[:-H], s.values[H:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    return np.mean(np.abs(b[ok] - a[ok])), np.corrcoef(a[ok], b[ok])[0, 1]


X = {o: load(o) for o in ("bma", "openaq")}
rows = []
for o, df in X.items():
    for z in df.columns:
        s = df[z]
        r = dict(client=o, zone=z, mean=s.mean(), std=s.std(), sim=X["bma"][z].corr(X["openaq"][z]))
        for H in (1, 6, 24):
            r[f"chg_{H}"], r[f"ac_{H}"] = stats(s, H)
        rows.append(r)
Z = pd.DataFrame(rows)

G = pd.read_csv(F / "sc2_zone_win_map_mu0.1_circles.csv")
print("Zone PM2.5 pattern, test period (median over 50 zones):")
print(Z.groupby("client")[["mean", "std", "chg_1", "chg_6", "chg_24", "ac_1", "ac_6", "ac_24", "sim"]]
      .median().round(2).to_string())

for o in ("bma", "openaq"):
    for H in (1, 6, 24):
        d = G[(G.client == o) & (G.horizon_h == H)].merge(Z[Z.client == o], on="zone")
        assert len(d) == 50, len(d)
        print(f"\n{o.upper()} {H} h  (FedProx wins {int((d.pct > 0).sum())}/50, median gain {d.pct.median():.1f} %)")
        for v in ("local_mse", "mean", "std", f"chg_{H}", f"ac_{H}", "sim"):
            b = pd.qcut(d[v].rank(method="first"), 3, labels=["low", "mid", "high"])
            parts = []
            for lab, g in d.groupby(b, observed=True):
                parts.append(f"{lab}: {int((g.pct > 0).sum()):2d}/{len(g)} win, med {g.pct.median():6.1f}%"
                             f" ({v} {g[v].min():.2f}-{g[v].max():.2f})")
            print(f"  {v:9s} | " + " | ".join(parts))
Z.round(4).to_csv(F / "sc2_zone_pattern_test.csv", index=False)
print("\nsaved ->", F / "sc2_zone_pattern_test.csv")
