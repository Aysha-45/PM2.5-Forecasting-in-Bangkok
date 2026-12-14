"""Scenario 1, centralized with cross-source inputs: each client's city-average
windows get the OTHER client's PM2.5 appended as an extra input feature.

  bma_*.npz    : BMA PM2.5 + weather + coverage + OpenAQ PM2.5  -> BMA PM2.5 (t+1)
  openaq_*.npz : OpenAQ PM2.5 + weather + coverage + BMA PM2.5  -> OpenAQ PM2.5 (t+1)

Built from the existing windowed_cityavg/ files (same hours, same order), which
are not modified. The extra PM2.5 is appended LAST so feature 0 stays the
client's own PM2.5 (common_train.WindowedDataset takes the target scaling from it).

    python3 build_windows_cityavg_cross.py --src ./windowed_cityavg --out ./windowed_cityavg_cross
    python3 train_local_cityavg.py --windowed_dir ./windowed_cityavg_cross --org bma ...
"""
import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--src", default="./windowed_cityavg")
p.add_argument("--out", default="./windowed_cityavg_cross")
a = p.parse_args()
src, out = Path(a.src), Path(a.out)
out.mkdir(parents=True, exist_ok=True)

OTHER = {"bma": "openaq", "openaq": "bma"}
for split in ("train", "test"):
    d = {org: dict(np.load(src / f"{org}_{split}.npz", allow_pickle=True)) for org in OTHER}
    if not np.array_equal(d["bma"]["target_time"], d["openaq"]["target_time"]):
        raise SystemExit(f"{split}: BMA and OpenAQ windows are not on the same hours")
    for org, other in OTHER.items():
        w = dict(d[org])
        w["X"] = np.concatenate([d[org]["X"], d[other]["X"][..., :1]], axis=-1)
        w["X_mask"] = np.concatenate([d[org]["X_mask"], d[other]["X_mask"][..., :1]], axis=-1)
        np.savez(out / f"{org}_{split}.npz", **w)
        print(f"{org}_{split}: X {d[org]['X'].shape} -> {w['X'].shape}, target = {org} PM2.5")
print("saved ->", out)
