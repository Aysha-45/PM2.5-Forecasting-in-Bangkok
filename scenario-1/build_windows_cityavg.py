"""Scenario 1: city-wide PM2.5 prediction. Collapses ALL districts within an
org into ONE mask-weighted average "city" series before windowing -- this
predicts the WHOLE CITY's PM2.5, not any single district (contrast with
scenario-2's per-district models).

Reuses the same per-district prepared_dir (from prepare_data.py) as input --
no need to re-clean raw data, just re-aggregate it differently.

A coverage feature (fraction of districts with an observed PM2.5 reading
that hour) is appended so the model can tell "few districts reporting" apart
from "many districts reporting, all clean."

TRAIN: 2024-09-01 -> 2025-03-31   TEST: 2026-01-01 -> 2026-03-31 (same as scenario-2)

Usage: python build_windows_cityavg.py --prepared_dir ./prepared_scenario2 --outdir ./windowed_cityavg
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

_LOG_LINES = []


def log(msg=""):
    print(msg)
    _LOG_LINES.append(str(msg))


def load_org(prepared_dir, org):
    prepared_dir = Path(prepared_dir)
    d = np.load(prepared_dir / f"{org}_data.npz", allow_pickle=True)
    ts = pd.read_csv(prepared_dir / f"{org}_timestamps.csv")
    timestamps = pd.to_datetime(ts[ts.columns[0]]).values
    return d["data"], d["mask"], list(d["features"]), timestamps


def city_average(data, mask, pm25_idx):
    """data, mask: (T, N, F). Returns city_data, city_mask: (T, F+1) --
    mask-weighted mean across districts per feature, plus an appended
    coverage feature (fraction of districts observed for PM2.5 that hour,
    always considered 'observed' itself)."""
    T, N, F = data.shape
    n_obs = mask.sum(axis=1)  # (T, F)
    summed = np.where(mask, data, 0.0).sum(axis=1)  # (T, F)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        avg = np.divide(summed, n_obs, out=np.full((T, F), np.nan, dtype=np.float32), where=n_obs > 0)
    avg_mask = n_obs > 0  # (T, F)

    coverage = mask[:, :, pm25_idx].mean(axis=1).astype(np.float32)  # (T,)
    city_data = np.concatenate([avg, coverage[:, None]], axis=1)  # (T, F+1)
    city_mask = np.concatenate([avg_mask, np.ones((T, 1), dtype=bool)], axis=1)
    return city_data.astype(np.float32), city_mask


def which_split(t, train_start, train_end, test_start, test_end, cv_month=None,
                cv_scheme="blocked"):
    """Assign a timestamp to train / test / neither.

    cv_month (e.g. "2024-11") switches to cross-validation mode: that month
    becomes the TEST set. The original test window is unused. cv_month=None
    (the default) reproduces the standard chronological hold-out exactly.

    cv_scheme picks how the training months are chosen:
      "blocked"   - every other month of the training period (leave-one-month-out)
      "expanding" - only the months BEFORE cv_month, so training never sees the
                    future. Later months are left unused in that fold."""
    t = pd.Timestamp(t)
    if cv_month is not None:
        if not (train_start <= t < train_end):
            return None                      # outside the training period
        m = t.strftime("%Y-%m")
        if m == cv_month:
            return "test"
        if cv_scheme == "expanding":
            return "train" if m < cv_month else None    # strings sort as dates here
        return "train"
    if train_start <= t < train_end:
        return "train"
    if test_start <= t < test_end:
        return "test"
    return None


def build_windows(city_data, city_mask, timestamps, lookback, lookahead, pm25_idx,
                   train_start, train_end, test_start, test_end, cv_month=None,
                   cv_scheme="blocked"):
    T, F = city_data.shape
    window_len = lookback + lookahead
    buckets = {"train": [], "test": []}
    n_dropped = 0

    for start in range(T - window_len + 1):
        t0, t1 = start + lookback, start + lookback + lookahead
        target_times = timestamps[t0:t1]
        splits_hit = {which_split(t, train_start, train_end, test_start, test_end,
                                  cv_month, cv_scheme) for t in target_times}
        if len(splits_hit) != 1:
            n_dropped += 1
            continue
        split = splits_hit.pop()
        if split is None:
            continue

        x_mask = city_mask[start:start + lookback]              # (lookback, F)
        y_mask = city_mask[t0:t1, pm25_idx:pm25_idx + 1]         # (lookahead, 1)
        x = np.where(x_mask, city_data[start:start + lookback], 0.0)
        y = np.where(y_mask, city_data[t0:t1, pm25_idx:pm25_idx + 1], 0.0)

        # insert a singleton "district" axis (N=1) so shapes match
        # (window, lookback, N, F) that WindowedDataset/PlainLSTM expect
        buckets[split].append((x[:, None, :], x_mask[:, None, :],
                                y[:, None, :], y_mask[:, None, :], target_times[0]))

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
    p.add_argument("--outdir", default="./windowed_cityavg")
    p.add_argument("--lookback", type=int, default=24)
    p.add_argument("--lookahead", type=int, default=1)
    p.add_argument("--train_start", default="2024-09-01")
    p.add_argument("--train_end", default="2025-03-31 23:59:59")
    p.add_argument("--test_start", default="2026-01-01")
    p.add_argument("--test_end", default="2026-03-31 23:59:59")
    p.add_argument("--cv_month", default=None,
                   help="Cross-validation fold: hold out this month (YYYY-MM) from the "
                        "TRAINING period and use it as the test set. The remaining "
                        "training months become the training set; the normal test window "
                        "is unused. Omit for the standard chronological hold-out.")
    p.add_argument("--cv_scheme", default="blocked", choices=("blocked", "expanding"),
                   help="blocked: train on every OTHER month of the training period "
                        "(leave-one-month-out). expanding: train only on months BEFORE "
                        "--cv_month, so training never sees the future.")
    args = p.parse_args()

    train_start, train_end = pd.Timestamp(args.train_start), pd.Timestamp(args.train_end)
    test_start, test_end = pd.Timestamp(args.test_start), pd.Timestamp(args.test_end)
    log(f"TRAIN: {train_start} -> {train_end}")
    log(f"TEST:  {test_start} -> {test_end}")

    for org in [args.org1, args.org2]:
        log(f"\n{org}")
        data, mask, features, timestamps = load_org(args.prepared_dir, org)
        pm25_idx = features.index("PM2.5")
        city_data, city_mask = city_average(data, mask, pm25_idx)
        log(f"  {org}: {data.shape[1]} districts -> 1 city series "
            f"({city_data.shape[1]} features incl. coverage)")
        result = build_windows(city_data, city_mask, timestamps, args.lookback, args.lookahead, pm25_idx,
                                train_start, train_end, test_start, test_end,
                                cv_month=args.cv_month, cv_scheme=args.cv_scheme)
        save_split(result, org, args.outdir)

    log_path = Path(args.outdir) / "windowing_log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("\n".join(_LOG_LINES), encoding="utf-8")
    print(f"\nLog saved to {log_path.resolve()}")


if __name__ == "__main__":
    main()
