"""SC1 6 h / 24 h test-only evaluation on the fixed data -- NO training. Same method as sc1_eval_fixed_test.py (1 h):
the city-average windows are rebuilt at the given horizon from sc1_fixed_test/prepared (the fixed files, made by
sc1_eval_fixed_test.py), the training windows must be identical to the ones the models were trained on, and the saved
models (h32 b32 lr 0.001 dropout 0.1, 4 seeds, h32b32_lr0.001_dr0.1_h{H}/) are scored on the old and the fixed test
windows. Standardization uses the ORIGINAL training windows, exactly as in training.

    python3 -u sc1_eval_fixed_horizon.py --horizon 6  2>&1 | tee sc1_fixed_test/eval_h6.log
    python3 -u sc1_eval_fixed_horizon.py --horizon 24 2>&1 | tee sc1_fixed_test/eval_h24.log
"""
import argparse, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

p = argparse.ArgumentParser()
p.add_argument("--horizon", type=int, choices=(6, 24), required=True)
H = p.parse_args().horizon
HERE = Path(__file__).resolve().parent.parent   # data lives in the project folder; code in scenario-1/
CODE = Path(__file__).resolve().parent
OUT = HERE / "sc1_fixed_test"
OLD, NEW = HERE / f"windowed_cityavg_h{H}", OUT / f"windowed_cityavg_h{H}"
RUN = HERE / "scenario-1" / "runs" / f"h32b32_lr0.001_dr0.1_h{H}"
SEEDS = ["7", "42", "123", "2024"]
HID, DROP = 32, 0.1
RUNS = {"Local": ("local/s{s}", "{org}_cityavg_model.pt"),
        **{name: (f"fl/s{{s}}_mu{mu}", "{org}_cityavg_fedavg_model.pt")
           for name, mu in (("FedAvg mu=0", "0"), ("FedProx mu=0.01", "0.01"), ("FedProx mu=0.1", "0.1"),
                            ("FedProx mu=1.0", "1.0"))}}

# ------------------------------------------------------------------ 1) fixed windows at this horizon
r = subprocess.run([sys.executable, "-u", "build_windows_cityavg.py", "--prepared_dir", str(OUT / "prepared"),
                    "--outdir", str(NEW), "--lookahead", str(H)], cwd=CODE, capture_output=True, text=True)
print(r.stdout)
if r.returncode:
    sys.exit(r.stderr)

print(f"windows h{H}: train identical to the originals? / test identical?")
for org in ("bma", "openaq"):
    same = []
    for sp in ("train", "test"):
        a, b = np.load(OLD / f"{org}_{sp}.npz"), np.load(NEW / f"{org}_{sp}.npz")
        same.append(all(a[k].shape == b[k].shape and np.array_equal(a[k], b[k]) for k in ("X", "X_mask", "Y", "Y_mask")))
    print(f"  {org:6s} train {'identical' if same[0] else 'DIFFERENT'}   test {'identical' if same[1] else 'changed'}")
    assert same[0], "training windows changed -- a test-only evaluation would not be valid"


# ------------------------------------------------------------------ 2) evaluate saved models, old vs fixed test
def metrics(model, ds):
    model.eval()
    p, y, m = [], [], []
    with torch.no_grad():
        for X, Xm, Y, Ym in DataLoader(ds, batch_size=512):
            p.append(model(X, Xm).numpy()); y.append(Y.numpy()); m.append(Ym.numpy())
    p, y, m = (np.concatenate(v).reshape(-1) for v in (p, y, m))
    k = m.astype(bool)
    pr = p[k] * ds.pm25_std + ds.pm25_mean
    ob = y[k] * ds.pm25_std + ds.pm25_mean
    e = pr - ob
    nz = np.abs(ob) > 1e-6
    return dict(mse=float(np.mean(e ** 2)), mae=float(np.mean(np.abs(e))),
                mape=float(np.mean(np.abs(e[nz] / ob[nz])) * 100), n=int(k.sum()))


rows = []
for org in ("bma", "openaq"):
    tr = WindowedDataset(OLD / f"{org}_train.npz")
    te = {v: WindowedDataset(d / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std)
          for v, d in (("old", OLD), ("new", NEW))}
    for method, (pat, mfile) in RUNS.items():
        for s in SEEDS:
            d = RUN / pat.format(s=s)
            m = PlainLSTM(tr.X.shape[-1], HID, 1, tr.Y.shape[1], DROP)
            m.load_state_dict(torch.load(d / mfile.format(org=org), map_location="cpu"))
            summ = pd.read_csv(d / "summary.csv").set_index("org").test_mse[org]
            o, n = metrics(m, te["old"]), metrics(m, te["new"])
            rows.append(dict(method=method, org=org, seed=s, summary_mse=summ,
                             **{f"old_{k}": v for k, v in o.items()}, **{f"new_{k}": v for k, v in n.items()}))
R = pd.DataFrame(rows)
R.to_csv(OUT / f"eval_h{H}_per_seed.csv", index=False)
print(f"\ncheck: old-test MSE recomputed from the saved models vs summary.csv: max |diff| "
      f"{np.abs(R.old_mse - R.summary_mse).max():.1e}")
print(f"\nSC1 {H} h, mean +- SD over 4 seeds (PM2.5 units). old -> fixed test data")
for org in ("bma", "openaq"):
    for method in RUNS:
        g = R[(R.org == org) & (R.method == method)]
        print(f"  {org:6s} {method:16s} MSE old {g.old_mse.mean():7.3f} -> new {g.new_mse.mean():7.3f} +- {g.new_mse.std():.3f}"
              f" | MAE new {g.new_mae.mean():.3f} | MAPE new {g.new_mape.mean():.2f}%")
print("\nsaved ->", OUT / f"eval_h{H}_per_seed.csv")
