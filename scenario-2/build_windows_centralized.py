"""Scenario 2 centralized, window preparation: per zone, concatenate the two
clients' PM2.5 into one input row alongside that zone's BMA weather.

Per zone, one row per hour (5,088 train / 2,160 test windows):

    BMA weather | BMA PM2.5 | OpenAQ PM2.5   ->  BMA PM2.5    (t+1)   [bma_*.npz]
    BMA weather | OpenAQ PM2.5 | BMA PM2.5   ->  OpenAQ PM2.5 (t+1)   [openaq_*.npz]

Both files carry the same information and the same BMA weather; they differ only
in which client's PM2.5 is predicted. Each client's own PM2.5 stays in feature 0,
because common_train.WindowedDataset takes the target's scaling statistics from it.

Built from windowed_stuck12/ (not modified), pairing zones by matched_stations.csv.

    python3 build_windows_centralized.py --src ./windowed_stuck12 \
        --matched_csv ./matched_stuck12/matched_stations.csv --out ./centralized
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--src", default="./windowed_stuck12")
p.add_argument("--matched_csv", default="./matched_stuck12/matched_stations.csv")
p.add_argument("--out", default="./centralized")
p.add_argument("--own_weather", action="store_true",
               help="each client keeps its OWN weather (OpenAQ file: OpenAQ weather) instead of BMA weather for both")
a = p.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)

m = pd.read_csv(a.matched_csv)
OTHER = {"bma": "openaq", "openaq": "bma"}
for split in ("train", "test"):
    d = {org: dict(np.load(src / f"{org}_{split}.npz", allow_pickle=True)) for org in OTHER}
    if not np.array_equal(d["bma"]["target_time"], d["openaq"]["target_time"]):
        raise SystemExit(f"{split}: BMA and OpenAQ windows are not on the same hours")

    for org, other in OTHER.items():
        X, X_mask = d[org]["X"].copy(), d[org]["X_mask"].copy()
        extra = np.zeros(X.shape[:3] + (1,), dtype=X.dtype)
        extra_mask = np.zeros(X_mask.shape[:3] + (1,), dtype=X_mask.dtype)
        for b, o in zip(m["bma_index"], m["openaq_index"]):
            own, oth = (b, o) if org == "bma" else (o, b)
            if not a.own_weather:
                X[:, :, own, 1:] = d["bma"]["X"][:, :, b, 1:]        # BMA weather for both files
                X_mask[:, :, own, 1:] = d["bma"]["X_mask"][:, :, b, 1:]
            extra[:, :, own, 0] = d[other]["X"][:, :, oth, 0]        # the other client's PM2.5
            extra_mask[:, :, own, 0] = d[other]["X_mask"][:, :, oth, 0]
        w = dict(d[org])
        w["X"] = np.concatenate([X, extra], axis=-1)
        w["X_mask"] = np.concatenate([X_mask, extra_mask], axis=-1)
        np.savez(out / f"{org}_{split}.npz", **w)
        print(f"{org}_{split}: X {d[org]['X'].shape} -> {w['X'].shape}  "
              f"({org if a.own_weather else 'BMA'} weather + {org} PM2.5 + {other} PM2.5 -> {org} PM2.5)")
print("saved ->", out)
