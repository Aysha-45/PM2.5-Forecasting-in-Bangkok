"""Build (lookback -> lookahead) windows with train/test split.

TRAIN: 2024-09-01 -> 2025-03-31   TEST: 2026-01-01 -> 2026-03-31
Usage: python build_windows.py --prepared_dir ./prepared --outdir ./windowed
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_START = pd.Timestamp("2024-09-01")
TRAIN_END = pd.Timestamp("2025-03-31 23:59:59")
TEST_START = pd.Timestamp("2026-01-01")
TEST_END = pd.Timestamp("2026-03-31 23:59:59")

_LOG_LINES = []


def log(msg=""):
    print(msg)
    _LOG_LINES.append(str(msg))


def load_org(prepared_dir, org):
    prepared_dir = Path(prepared_dir)
    d = np.load(prepared_dir / f"{org}_data.npz", allow_pickle=True)
    ts = pd.read_csv(prepared_dir / f"{org}_timestamps.csv")
    timestamps = pd.to_datetime(ts[ts.columns[0]]).values
    return {"data": d["data"], "mask": d["mask"], "stations": list(d["stations"]),
            "features": list(d["features"]), "timestamps": timestamps}


def which_split(t, train_start, train_end, test_start, test_end):
    t = pd.Timestamp(t)
    if train_start <= t < train_end:
        return "train"
    if test_start <= t < test_end:
        return "test"
    return None


def build_windows(org_data, lookback, lookahead, pm25_idx, train_start, train_end, test_start, test_end):
    data, mask, timestamps = org_data["data"], org_data["mask"], org_data["timestamps"]
    T = data.shape[0]
    window_len = lookback + lookahead
    buckets = {"train": [], "test": []}
    n_dropped = 0

    for start in range(T - window_len + 1):
        t0, t1 = start + lookback, start + lookback + lookahead
        target_times = timestamps[t0:t1]
        splits_hit = {which_split(t, train_start, train_end, test_start, test_end) for t in target_times}
        if len(splits_hit) != 1:
            n_dropped += 1
            continue
        split = splits_hit.pop()
        if split is None:
            continue

        x_mask = mask[start:start + lookback]
        y_mask = mask[t0:t1, :, pm25_idx:pm25_idx + 1]
        x = np.where(x_mask, data[start:start + lookback], 0.0)
        y = np.where(y_mask, data[t0:t1, :, pm25_idx:pm25_idx + 1], 0.0)
        buckets[split].append((x, x_mask, y, y_mask, target_times[0]))

    if n_dropped:
        log(f"  Dropped {n_dropped} window(s) crossing a split boundary")

    result = {}
    for split, items in buckets.items():
        if not items:
            result[split] = None
            continue
        xs, xms, ys, yms, tts = zip(*items)
        result[split] = {"X": np.stack(xs).astype(np.float32), "X_mask": np.stack(xms).astype(bool),
                          "Y": np.stack(ys).astype(np.float32), "Y_mask": np.stack(yms).astype(bool),
                          "target_time": np.array(tts)}
    return result


def save_split(result, org, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for split, arrs in result.items():
        if arrs is None:
            log(f"  [WARNING] {org}/{split}: no windows produced")
            continue
        path = outdir / f"{org}_{split}.npz"
        np.savez_compressed(path, X=arrs["X"], X_mask=arrs["X_mask"],
                             Y=arrs["Y"], Y_mask=arrs["Y_mask"], target_time=arrs["target_time"])
        log(f"  {org}/{split}: {arrs['X'].shape[0]} windows -> {path.name} "
            f"(X observed {100 * arrs['X_mask'].mean():.1f}%, Y observed {100 * arrs['Y_mask'].mean():.1f}%)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepared_dir", required=True)
    p.add_argument("--org1", default="bma")
    p.add_argument("--org2", default="openaq")
    p.add_argument("--outdir", default="./windowed")
    p.add_argument("--lookback", type=int, default=24)
    p.add_argument("--lookahead", type=int, default=1)
    p.add_argument("--train_start", default="2024-09-01")
    p.add_argument("--train_end", default="2025-03-31 23:59:59")
    p.add_argument("--test_start", default="2026-01-01")
    p.add_argument("--test_end", default="2026-03-31 23:59:59")
    args = p.parse_args()

    train_start, train_end = pd.Timestamp(args.train_start), pd.Timestamp(args.train_end)
    test_start, test_end = pd.Timestamp(args.test_start), pd.Timestamp(args.test_end)
    log(f"TRAIN: {train_start} -> {train_end}")
    log(f"TEST:  {test_start} -> {test_end}")

    for org in [args.org1, args.org2]:
        log(f"\n{org}")
        org_data = load_org(args.prepared_dir, org)
        pm25_idx = org_data["features"].index("PM2.5")
        result = build_windows(org_data, args.lookback, args.lookahead, pm25_idx,
                                train_start, train_end, test_start, test_end)
        save_split(result, org, args.outdir)

    log_path = Path(args.outdir) / "windowing_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(_LOG_LINES), encoding="utf-8")
    print(f"\nLog saved to {log_path.resolve()}")


if __name__ == "__main__":
    main()
