"""SC2 persistence at several forecast horizons h (1, 3, 6, 12, 24 h ahead).
Forecast(T) = last OBSERVED PM2.5 in the 24-hour input window that ends h hours before the target T, i.e. in
[T-h-23, T-h]; for h = 1 this is exactly persistence_sc2.py on the windowed test set. Targets T = 2026-01-01 00:00 ..
2026-03-31 23:00, scored where the target is observed and the input window has >= 1 observed value.
Per zone: MSE, RMSE = sqrt(MSE), MAE, MAPE (|y| > 1e-3); then mean over the 50 zones.

    python3 -u persistence_sc2_horizons.py --prepared_dir prepared_stuck12_new --tag _new 2>&1 | tee persistence_sc2_horizons_new.log
"""
import argparse
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--prepared_dir", default="prepared_stuck12_new")
p.add_argument("--horizons", default="1 3 6 12 24")
p.add_argument("--tag", default="_new", help="suffix for the output csv names")
a = p.parse_args()
EPS = 1e-3
rows = []
for org in ("bma", "openaq"):
    d = np.load(f"{a.prepared_dir}/{org}_data.npz", allow_pickle=True)
    t = pd.to_datetime(pd.read_csv(f"{a.prepared_dir}/{org}_timestamps.csv").iloc[:, 0])
    pm = pd.DataFrame(np.where(d["mask"][:, :, 0], d["data"][:, :, 0], np.nan), index=t, columns=list(d["stations"]))
    last24 = pm.ffill(limit=23)                       # value at t = last observed in [t-23, t]
    y = pm.loc["2026-01-01":"2026-03-31 23:00"]
    for h in map(int, a.horizons.split()):
        fc = last24.shift(h).loc[y.index]               # last observed in [T-h-23, T-h]
        for z in y:
            ok = y[z].notna() & fc[z].notna(); e = (fc[z] - y[z])[ok]; v = y[z][ok].abs() > EPS; mse = (e ** 2).mean()
            rows.append(dict(org=org, horizon=h, zone=z, n=int(ok.sum()), n_excluded=int((y[z].notna() & ~ok).sum()), mse=mse,
                             rmse=np.sqrt(mse), mae=e.abs().mean(), mape=100 * (e[v].abs() / y[z][ok][v].abs()).mean()))

R = pd.DataFrame(rows); R.to_csv(f"sc2_persistence_horizons_per_zone{a.tag}.csv", index=False)
S = R.groupby(["org", "horizon"]).agg(zones=("zone", "count"), targets=("n", "sum"), excluded=("n_excluded", "sum"),
                                       mean_zone_mse=("mse", "mean"), mean_zone_rmse=("rmse", "mean"),
                                       mean_zone_mae=("mae", "mean"), mean_zone_mape=("mape", "mean")).reset_index()
S.to_csv(f"sc2_persistence_horizons_summary{a.tag}.csv", index=False)
print(f"data: {a.prepared_dir}")
print(S.round(3).to_string(index=False))
print(f"saved -> sc2_persistence_horizons_per_zone{a.tag}.csv, sc2_persistence_horizons_summary{a.tag}.csv")
