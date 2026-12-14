"""Table II, Scenario 2, on the fixed test data: MSE / MAE / RMSE / MAPE -- NO training. Each metric is computed per
zone, averaged over the 50 zones per seed, then mean +- SD over the 4 seeds (as the Table II note says).
  Local / FedAvg / FedProx : the saved models of sc2_eval_fixed_test.py (same configurations) on sc2_fixed_test/windowed;
                             metrics as common_train.evaluate / masked_mape. Checked first on the old test windows against
                             each run's own summary file.
  Centralized              : the retrain on the fixed windows (sc2_fixed_test/cg_*), per-district test metrics.
  Persistence              : fixed test data (sc2_persistence_per_zone_fixed.csv, persistence_sc2.py --tag _fixed).

    python3 -u sc2_table_fixed_test.py 2>&1 | tee sc2_fixed_test/table_metrics.log
"""
import glob, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from model_lstm_plain import PlainLSTM

torch.set_num_threads(4)
HERE = Path(__file__).resolve().parent
OUT = HERE / "sc2_fixed_test"
SEEDS = ["7", "42", "123", "2024"]
FL = "config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu"
RUNS = {  # (method, mu): {org: (folder pattern, hidden, dropout)} -- same as sc2_eval_fixed_test.py
    ("local", "–"): {"bma": ("config_runs/h8_b32/sc2_local_h8b32_a0.001_p0.3_adam_e100_s{s}", 8, 0.3),
                     "openaq": ("config_runs/h16_b32_lr0.01_dr0.3/sc2_local_h16b32_a0.01_p0.3_adam_e100_s{s}", 16, 0.3)},
    **{("FedAvg" if mu == "0" else "FedProx", mu): {org: (FL + mu, 16, 0.3) for org in ("bma", "openaq")}
       for mu in ("0", "0.01", "0.1", "1.0")},
}
CENTRAL = {"bma": "cg_h8_b32_lr0.001_dr0.3", "openaq": "cg_h16_b32_lr0.001_dr0.3"}
mt = pd.read_csv(HERE / "matched_stuck12" / "matched_stations.csv").set_index("station")


def arrays(p):
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in ("X", "X_mask", "Y", "Y_mask")}


def zone(a, i, mean=None, std=None):
    """one zone's windows, standardized exactly as common_train.WindowedDataset does (as in sc2_eval_fixed_test.py)"""
    X, Xm = a["X"][:, :, [i], :].astype(np.float32), a["X_mask"][:, :, [i], :].astype(bool)
    Y, Ym = a["Y"][:, :, [i], :].astype(np.float32), a["Y_mask"][:, :, [i], :].astype(bool)
    if mean is None:
        F = X.shape[-1]
        fx, fm = X.reshape(-1, F), Xm.reshape(-1, F)
        mean, std = np.zeros(F, dtype=np.float32), np.ones(F, dtype=np.float32)
        for f in range(F):
            v = fx[fm[:, f], f]
            if len(v):
                mean[f], std[f] = v.mean(), max(v.std(), 1e-6)
        return mean, std
    X = np.where(Xm, (X - mean) / std, 0.0).astype(np.float32)
    Y = np.where(Ym, (Y - mean[0]) / std[0], 0.0).astype(np.float32)
    return X, Xm, Y, Ym


def metrics(p, y, ok):
    """MSE / MAE / RMSE / MAPE in PM2.5 units; MAPE skips |target| <= 1e-3 as masked_mape does"""
    e, y = p[ok] - y[ok], y[ok]
    nz = np.abs(y) > 1e-3
    return dict(mse=float(np.mean(e ** 2)), mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))),
                mape=float(100 * np.mean(np.abs(e[nz]) / np.abs(y[nz]))))


rows, check = [], []
for org in ("bma", "openaq"):
    tr = arrays(HERE / "windowed_stuck12" / f"{org}_train.npz")
    stats = {z: zone(tr, int(mt.loc[z, f"{org}_index"])) for z in mt.index}
    del tr
    tests = {"old": arrays(HERE / "windowed_stuck12" / f"{org}_test.npz"), "new": arrays(OUT / "windowed" / f"{org}_test.npz")}
    T = {(v, z): zone(a, int(mt.loc[z, f"{org}_index"]), *stats[z]) for v, a in tests.items() for z in mt.index}
    for (method, mu), cfg in RUNS.items():
        pat, hid, dr = cfg[org]
        for s in SEEDS:
            d = glob.glob(str(HERE / pat.format(s=s)))
            assert len(d) == 1, (pat, s, d)
            st = torch.load(f"{d[0]}/models.pt", map_location="cpu", weights_only=False)[org]
            summ = next(pd.read_csv(f) for f in (f"{d[0]}/summary.csv", f"{d[0]}/per_location_fedavg_summary.csv")
                        if os.path.exists(f)).rename(columns={"location": "district"})
            summ = summ[summ.org == org].set_index("district")
            for z in mt.index:
                mean, std = stats[z]
                for v in ("old", "new"):
                    X, Xm, Y, Ym = T[(v, z)]
                    m = PlainLSTM(X.shape[-1], hid, 1, Y.shape[1], dr); m.load_state_dict(st[z]); m.eval()
                    with torch.no_grad():
                        p = np.concatenate([m(torch.from_numpy(X[b:b + 512]), torch.from_numpy(Xm[b:b + 512])).numpy()
                                            for b in range(0, len(X), 512)]).reshape(-1)
                    r = metrics(p * std[0] + mean[0], Y.reshape(-1) * std[0] + mean[0], Ym.reshape(-1))
                    if v == "old":
                        check.append(max(abs(r[k] - summ.loc[z, f"test_{k}"]) for k in ("mae", "rmse", "mape")
                                         if f"test_{k}" in summ.columns))
                    else:
                        rows.append(dict(method=method, mu=mu, org=org, seed=s, zone=z, **r))
        print(f"  evaluated {org} {method} mu={mu}", flush=True)
for org, cfg in CENTRAL.items():
    fs = sorted(glob.glob(str(OUT / cfg / f"*_{org}" / f"{org}_local_per_district_mae.csv")))
    assert len(fs) == 4, fs
    for f in fs:
        c = pd.read_csv(f)
        assert len(c) == 50, f
        s = f.split("_e100_s")[1].split("_")[0]
        rows += [dict(method="centralized", mu="–", org=org, seed=s, zone=r.district, mse=r.test_mse, mae=r.test_mae,
                      rmse=r.test_rmse, mape=r.test_mape) for r in c.itertuples()]
R = pd.DataFrame(rows)
R.to_csv(OUT / "table_metrics_per_zone_seed.csv", index=False)
print(f"\ncheck: old-test MAE/RMSE/MAPE recomputed vs the run summary files: max |diff| {max(check):.1e}")
ref = pd.read_csv(OUT / "eval_per_zone_seed.csv")
cur = R[R.method != "centralized"]
print(f"check: fixed-test MSE vs sc2_eval_fixed_test.py: max |diff| "
      f"{np.abs(np.sort(cur.mse.values) - np.sort(ref.new_mse.values)).max():.1e}")

P = pd.read_csv(HERE / "sc2_persistence_per_zone_fixed.csv").groupby("org")[["mse", "mae", "rmse", "mape"]].mean()
lines = [(org, "persistence", "–", *(f"{P.loc[org, c]:.2f}" for c in ("mse", "mae", "rmse", "mape"))) for org in ("bma", "openaq")]
S = R.groupby(["method", "mu", "org", "seed"], sort=False)[["mse", "mae", "rmse", "mape"]].mean()   # mean over 50 zones
order = [("local", "–"), ("centralized", "–")] + [k for k in RUNS if k[0] != "local"]
for method, mu in order:
    for org in ("bma", "openaq"):
        g = S.loc[(method, mu, org)]
        lines.append((org, method, mu, *(f"{g[c].mean():.2f} ± {g[c].std():.2f}" for c in ("mse", "mae", "rmse", "mape"))))
Tb = pd.DataFrame(lines, columns=["client", "method", "mu", "MSE", "MAE", "RMSE", "MAPE (%)"])
Tb["client"] = Tb.client.map({"bma": "BMA", "openaq": "OpenAQ"})
Tb.to_csv(OUT / "table_metrics.csv", index=False)
print("\nScenario 2, fixed test data: per zone, mean over 50 zones, mean ± SD over 4 seeds (persistence: no seed variation)")
print(Tb.to_string(index=False))
print("\nsaved ->", OUT / "table_metrics.csv", ",", OUT / "table_metrics_per_zone_seed.csv")
