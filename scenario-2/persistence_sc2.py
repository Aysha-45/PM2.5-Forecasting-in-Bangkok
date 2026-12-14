"""SC2 persistence -- the one persistence code for Scenario 2.
Forecast(t+1) = last OBSERVED PM2.5 in the 24-hour input window (X_mask; filled zeros never used), on the models' own test
windows (windowed_stuck12/{org}_test.npz, targets 2026-01-01 .. 2026-03-31). Scored where the target is observed (Y_mask)
and at least one input hour is observed -- the same targets as sc2_same_targets.py / sc2_blend_fixed.py.
Per zone: MSE = mean(e^2), RMSE = sqrt(MSE), MAE = mean|e|, MAPE = 100 mean(|e|/|y|) over |y| > 1e-3; then mean over 50 zones.

    python3 -u persistence_sc2.py 2>&1 | tee persistence_sc2.log
--windowed_dir / --prepared_dir / --tag run it on another data build (outputs get the tag), e.g. the new data:
    python3 -u persistence_sc2.py --windowed_dir windowed_stuck12_new --prepared_dir prepared_stuck12_new --tag _new
"""
import argparse
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--windowed_dir", default="windowed_stuck12")
p.add_argument("--prepared_dir", default="prepared_stuck12")
p.add_argument("--tag", default="", help="suffix for the output csv names")
a = p.parse_args()
EPS = 1e-3
rows = []
for org in ("bma", "openaq"):
    W = dict(np.load(f"{a.windowed_dir}/{org}_test.npz"))
    names = pd.read_csv(f"{a.prepared_dir}/{org}_stations.csv").station.tolist()
    for i, z in enumerate(names):
        y = W["Y"][:, 0, i, 0]; ym = W["Y_mask"][:, 0, i, 0].astype(bool)
        xm = W["X_mask"][:, :, i, 0].astype(bool)
        c = ym & xm.any(1)
        last = np.array([W["X"][k, np.flatnonzero(xm[k])[-1], i, 0] if xm[k].any() else np.nan for k in range(len(y))])
        e = last[c] - y[c]; v = np.abs(y[c]) > EPS; mse = np.mean(e ** 2)
        rows.append(dict(org=org, zone=z, n=int(c.sum()), n_excluded=int((ym & ~c).sum()), mse=mse, rmse=np.sqrt(mse),
                         mae=np.mean(np.abs(e)), mape=100 * np.mean(np.abs(e[v]) / np.abs(y[c][v]))))

R = pd.DataFrame(rows); R.to_csv(f"sc2_persistence_per_zone{a.tag}.csv", index=False)
S = R.groupby("org").agg(zones=("zone", "count"), targets=("n", "sum"), excluded=("n_excluded", "sum"), mean_zone_mse=("mse", "mean"),
                         mean_zone_rmse=("rmse", "mean"), mean_zone_mae=("mae", "mean"), mean_zone_mape=("mape", "mean")).reset_index()
S.to_csv(f"sc2_persistence_summary{a.tag}.csv", index=False)
print(f"data: {a.windowed_dir}, {a.prepared_dir}")
print(S.round(3).to_string(index=False))
print(f"saved -> sc2_persistence_per_zone{a.tag}.csv, sc2_persistence_summary{a.tag}.csv")
