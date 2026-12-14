"""SC1 test-only evaluation on the fixed data -- NO training. SC1 is the 50-zone city average of the same prepared data
as SC2, so the windows are rebuilt from scenario-2/data (the fixed files) with the existing prepare_data.py,
build_windows_cityavg.py and build_windows_cityavg_cross.py, and the saved models (Table I SC1: h32 b32 lr 0.001
dropout 0.1, 4 seeds) are scored on the old test windows (windowed_cityavg[_cross]) and on the new ones.
Standardization uses the ORIGINAL training windows, exactly as in training. Persistence: persistence_sc1.py.

    python3 -u sc1_eval_fixed_test.py 2>&1 | tee sc1_fixed_test/eval.log
"""
import os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

HERE = Path(__file__).resolve().parent.parent   # data lives in the project folder; code in scenario-1/
CODE = Path(__file__).resolve().parent
DATA = HERE / "scenario-2" / "data"
OUT = HERE / "sc1_fixed_test"
SEEDS = ["7", "42", "123", "2024"]
HID, DROP = 32, 0.1
RUNS = {  # method: (folder pattern, model file pattern, windows used: plain city average or the cross-source ones)
    "Local": ("scenario-1/runs/h32_b32/final_local_e100_s{s}_h32_b32_d0.1_adam_lr0.001", "{org}_cityavg_model.pt", "plain"),
    **{name: (f"scenario-1/runs/h32_b32/final_fl_r50le2_s{{s}}_h32_b32_d0.1_adam_lr0.001_mu{mu}", "{org}_cityavg_fedavg_model.pt", "plain")
       for name, mu in (("FedAvg mu=0", "0"), ("FedProx mu=0.01", "0.01"), ("FedProx mu=0.1", "0.1"), ("FedProx mu=1.0", "1.0"))},
    "Centralized": ("scenario-1/centralized/results_central_sweep/h32_b32_d0.1_lr0.001/s{s}", "{org}_central_cityavg_model.pt", "cross"),
}
WIN = {"plain": ("windowed_cityavg", OUT / "windowed_cityavg"), "cross": ("windowed_cityavg_cross", OUT / "windowed_cityavg_cross")}


def run(cmd):
    print("\n$", " ".join(str(c) for c in cmd[2:]))
    r = subprocess.run([str(c) for c in cmd], cwd=CODE, capture_output=True, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if "stuck >=" not in l))
    if r.returncode:
        sys.exit(r.stderr)


# ------------------------------------------------------------------ 1) rebuild from the fixed files
(OUT / "raw").mkdir(parents=True, exist_ok=True)
for org, src in (("bma", DATA / "bma"), ("openaq", DATA / "openaq ")):
    if not (OUT / "raw" / org).exists():
        os.symlink(src, OUT / "raw" / org)
py = [sys.executable, "-u"]
run(py + ["prepare_data.py", "--root", OUT / "raw", "--outdir", OUT / "prepared", "--stuck_hours", "12"])
run(py + ["build_windows_cityavg.py", "--prepared_dir", OUT / "prepared", "--outdir", OUT / "windowed_cityavg"])
run(py + ["build_windows_cityavg_cross.py", "--src", OUT / "windowed_cityavg", "--out", OUT / "windowed_cityavg_cross"])

# ------------------------------------------------------------------ 2) what changed
print("\n2) rebuilt prepared data vs scenario-2/prepared_stuck12 (the data all models used)")
for org in ("bma", "openaq"):
    A = np.load(HERE / "scenario-2" / "prepared_stuck12" / f"{org}_data.npz", allow_pickle=True)
    B = np.load(OUT / "prepared" / f"{org}_data.npz", allow_pickle=True)
    assert list(A["stations"]) == list(B["stations"])
    diff = ~((A["data"] == B["data"]) | (np.isnan(A["data"]) & np.isnan(B["data"])))
    t = pd.to_datetime(pd.read_csv(OUT / "prepared" / f"{org}_timestamps.csv").iloc[:, 0])
    zones = [A["stations"][i] for i in np.flatnonzero(diff.any((0, 2)))]
    hrs = t[diff.any((1, 2))]
    print(f"  {org:6s}: {len(zones)} zones differ" + (f" ({', '.join(zones)}), hours {hrs.min()} .. {hrs.max()}" if zones else ""))
print("\n   windows: train identical to the originals? / test identical?")
for kind, (old, new) in WIN.items():
    for org in ("bma", "openaq"):
        same = []
        for sp in ("train", "test"):
            a, b = np.load(HERE / old / f"{org}_{sp}.npz"), np.load(new / f"{org}_{sp}.npz")
            same.append(all(np.array_equal(a[k], b[k]) for k in ("X", "X_mask", "Y", "Y_mask")))
        print(f"  {old:24s} {org:6s} train {'identical' if same[0] else 'DIFFERENT'}   test {'identical' if same[1] else 'changed'}")
        assert same[0], "training windows changed -- a test-only evaluation would not be valid"


# ------------------------------------------------------------------ 3) evaluate saved models, old vs new test
def mse(model, ds):
    model.eval()
    p, y, m = [], [], []
    with torch.no_grad():
        for X, Xm, Y, Ym in DataLoader(ds, batch_size=512):
            p.append(model(X, Xm).numpy()); y.append(Y.numpy()); m.append(Ym.numpy())
    p, y, m = (np.concatenate(v).reshape(-1) for v in (p, y, m))
    e = (p - y)[m.astype(bool)] * ds.pm25_std
    return float(np.mean(e ** 2)), int(m.sum())


rows = []
for method, (pat, mfile, kind) in RUNS.items():
    old_dir, new_dir = WIN[kind]
    for org in ("bma", "openaq"):
        tr = WindowedDataset(HERE / old_dir / f"{org}_train.npz")
        te = {v: WindowedDataset(d / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std)
              for v, d in (("old", HERE / old_dir), ("new", new_dir))}
        for s in SEEDS:
            d = HERE / pat.format(s=s)
            m = PlainLSTM(tr.X.shape[-1], HID, 1, tr.Y.shape[1], DROP)
            m.load_state_dict(torch.load(d / mfile.format(org=org), map_location="cpu"))
            summ = pd.read_csv(d / "summary.csv").set_index("org").test_mse[org]
            (mo, no), (mn, nn) = mse(m, te["old"]), mse(m, te["new"])
            rows.append(dict(method=method, org=org, seed=s, summary_mse=summ, old_mse=mo, new_mse=mn, old_n=no, new_n=nn))
R = pd.DataFrame(rows)
R.to_csv(OUT / "eval_per_seed.csv", index=False)
print(f"\n3a) check: old-test MSE recomputed from the saved models vs summary.csv: max |diff| {np.abs(R.old_mse - R.summary_mse).max():.1e}")
print("\n3b) SC1 test MSE, mean +- SD over 4 seeds, old -> fixed test data")
for org in ("bma", "openaq"):
    for method in RUNS:
        g = R[(R.org == org) & (R.method == method)]
        print(f"  {org:6s} {method:16s} old {g.old_mse.mean():6.3f} +- {g.old_mse.std():.3f}   new {g.new_mse.mean():6.3f} +- {g.new_mse.std():.3f}"
              f"   (targets {g.old_n.iloc[0]} -> {g.new_n.iloc[0]})")

# ------------------------------------------------------------------ 4) persistence
print("\n4) persistence (persistence_sc1.py)")
run(py + ["persistence_sc1.py", "--windowed_dir", OUT / "windowed_cityavg", "--out", OUT / "persistence_sc1_fixed.csv"])
if (HERE / "scenario-1" / "csv" / "persistence_sc1.csv").exists():
    print("old (persistence_sc1.csv):\n" + pd.read_csv(HERE / "scenario-1" / "csv" / "persistence_sc1.csv").round(3).to_string(index=False))
print("\nsaved ->", OUT / "eval_per_seed.csv")
