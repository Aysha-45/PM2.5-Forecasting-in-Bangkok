"""Table II, Scenario 1, on the fixed test data: MSE / MAE / RMSE / MAPE, mean +- SD over 4 seeds -- NO training.
Same saved models and windows as sc1_eval_fixed_test.py (run that first: it builds sc1_fixed_test/windowed_cityavg[_cross]);
metrics from common_train.evaluate, exactly as in training. Each run is first checked against its own summary.csv on the
old test windows. Persistence: on the fixed test data (sc1_fixed_test/persistence_sc1_fixed.csv, sc1_eval_fixed_test.py).

    python3 -u sc1_table_fixed_test.py 2>&1 | tee sc1_fixed_test/table_metrics.log
"""
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from common_train import WindowedDataset, evaluate
from model_lstm_plain import PlainLSTM

HERE = Path(__file__).resolve().parent.parent   # data lives in the project folder; code in scenario-1/
CODE = Path(__file__).resolve().parent
OUT = HERE / "sc1_fixed_test"
SEEDS = ["7", "42", "123", "2024"]
HID, DROP = 32, 0.1
RUNS = {  # same as sc1_eval_fixed_test.py: (method, mu): (folder pattern, model file pattern, windows)
    ("local", "–"): ("scenario-1/runs/h32_b32/final_local_e100_s{s}_h32_b32_d0.1_adam_lr0.001", "{org}_cityavg_model.pt", "plain"),
    ("centralized", "–"): ("scenario-1/centralized/results_central_sweep/h32_b32_d0.1_lr0.001/s{s}", "{org}_central_cityavg_model.pt", "cross"),
    **{("FedAvg" if mu == "0" else "FedProx", mu): (f"scenario-1/runs/h32_b32/final_fl_r50le2_s{{s}}_h32_b32_d0.1_adam_lr0.001_mu{mu}",
                                                    "{org}_cityavg_fedavg_model.pt", "plain") for mu in ("0", "0.01", "0.1", "1.0")},
}
WIN = {"plain": ("windowed_cityavg", OUT / "windowed_cityavg"), "cross": ("windowed_cityavg_cross", OUT / "windowed_cityavg_cross")}

rows, worst = [], 0.0
for (method, mu), (pat, mfile, kind) in RUNS.items():
    old_dir, new_dir = WIN[kind]
    for org in ("bma", "openaq"):
        tr = WindowedDataset(HERE / old_dir / f"{org}_train.npz")
        te = {v: DataLoader(WindowedDataset(d / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std), batch_size=512)
              for v, d in (("old", HERE / old_dir), ("new", new_dir))}
        for s in SEEDS:
            d = HERE / pat.format(s=s)
            m = PlainLSTM(tr.X.shape[-1], HID, 1, tr.Y.shape[1], DROP)
            m.load_state_dict(torch.load(d / mfile.format(org=org), map_location="cpu"))
            S = pd.read_csv(d / "summary.csv").set_index("org").loc[org]
            mae, rmse, mape = evaluate(m, te["old"], "cpu", tr.pm25_mean, tr.pm25_std)
            worst = max(worst, abs(mae - S.test_mae), abs(rmse - S.test_rmse), abs(mape - S.test_mape))
            mae, rmse, mape = evaluate(m, te["new"], "cpu", tr.pm25_mean, tr.pm25_std)
            rows.append(dict(method=method, mu=mu, org=org, seed=s, mse=rmse ** 2, mae=mae, rmse=rmse, mape=mape))
R = pd.DataFrame(rows)
R.to_csv(OUT / "table_metrics_per_seed.csv", index=False)
print(f"check: old-test MAE/RMSE/MAPE recomputed vs each run's summary.csv: max |diff| {worst:.1e}")
ref = pd.read_csv(OUT / "eval_per_seed.csv")
print(f"check: fixed-test MSE vs sc1_eval_fixed_test.py: max |diff| "
      f"{np.abs(np.sort(R.mse.values) - np.sort(ref.new_mse.values)).max():.1e}")

P = pd.read_csv(OUT / "persistence_sc1_fixed.csv").set_index("org")
lines = []
for org in ("bma", "openaq"):
    p = P.loc[org]
    lines.append((org, "persistence", "–", f"{p.mse:.2f}", f"{p.mae:.2f}", f"{p.rmse:.2f}", f"{p.mape:.2f}"))
for (method, mu) in RUNS:
    for org in ("bma", "openaq"):
        g = R[(R.method == method) & (R.mu == mu) & (R.org == org)]
        lines.append((org, method, mu, *(f"{g[c].mean():.2f} ± {g[c].std():.2f}" for c in ("mse", "mae", "rmse", "mape"))))
T = pd.DataFrame(lines, columns=["client", "method", "mu", "MSE", "MAE", "RMSE", "MAPE (%)"])
T["client"] = T.client.map({"bma": "BMA", "openaq": "OpenAQ"})
T.to_csv(OUT / "table_metrics.csv", index=False)
print("\nScenario 1, fixed test data (mean ± SD over 4 seeds; persistence: no seed variation)")
print(T.to_string(index=False))
print("\nsaved ->", OUT / "table_metrics.csv", ",", OUT / "table_metrics_per_seed.csv")
