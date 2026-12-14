"""Scenario 1 persistence baseline (city average, one hour ahead).

The forecast for hour t+1 is the last OBSERVED PM2.5 in the 24-hour input window
(normally hour t; an earlier hour only if the last ones are missing). It is scored
on exactly the LSTM's test windows, targets and mask (windowed_cityavg/{org}_test.npz),
so the numbers are directly comparable with the local / FL / centralized results.

The stored windows are in raw ug/m3 (the models' predictions are de-standardised
back to the same units in common_train.evaluate), and MAPE skips zero targets as
masked_mape does. No training is involved, so there is no seed variation.

    python3 persistence_sc1.py --out persistence_sc1.csv
"""
import argparse
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--windowed_dir", default="./windowed_cityavg")
p.add_argument("--out", default="persistence_sc1.csv")
a = p.parse_args()

rows = []
for org in ("bma", "openaq"):
    d = np.load(f"{a.windowed_dir}/{org}_test.npz")
    X, Xm = d["X"][:, :, 0, 0], d["X_mask"][:, :, 0, 0].astype(bool)   # (windows, 24) PM2.5 input + mask
    Y, Ym = d["Y"][:, 0, 0, 0], d["Y_mask"][:, 0, 0, 0].astype(bool)   # next-hour target + mask

    last = np.full(len(X), np.nan)              # last observed input hour of each window
    for i in range(len(X)):
        ok = np.flatnonzero(Xm[i])
        if len(ok):
            last[i] = X[i, ok[-1]]

    m = Ym & np.isfinite(last)                  # valid target AND a value to carry forward
    e = last[m] - Y[m]
    nz = Y[m] != 0
    rows.append({"org": org, "n_scored": int(m.sum()), "n_targets": int(Ym.sum()),
                 "mse": float((e ** 2).mean()), "rmse": float(np.sqrt((e ** 2).mean())),
                 "mae": float(np.abs(e).mean()),
                 "mape": float(100 * np.abs(e[nz] / Y[m][nz]).mean())})

R = pd.DataFrame(rows)
R.to_csv(a.out, index=False)
print(R.round(3).to_string(index=False))
print("saved ->", a.out)
