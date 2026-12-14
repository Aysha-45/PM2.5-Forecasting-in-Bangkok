"""SC1: LSTM (thesis, thesis/table_sc1_sc2.csv) vs GRU (scenario-1/runs_gru, run_sc1_gru.sh), same settings and fixed test
data. Test MSE / MAE / MAPE, mean over 4 seeds, for Centralized, Local and FedAvg at 1 / 6 / 24 h. No training.
    python3 -u thesis/compare_sc1_lstm_gru.py 2>&1 | tee thesis/compare_sc1_lstm_gru.log
-> thesis/compare_sc1_lstm_gru.csv
"""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent
SEEDS, HS = (7, 42, 123, 2024), (1, 6, 24)
KIND = {"Centralized": "central", "Local": "local", "FL": "fedavg"}

L = pd.read_csv(P / "thesis/table_sc1_sc2.csv").query("scenario == 'SC1'")
rows, missing = [], []
for H in HS:
    for org, CL in (("bma", "BMA"), ("openaq", "OpenAQ")):
        lstm = L[(L.horizon_h == H) & (L.client == CL)].iloc[0]
        for meth, kind in KIND.items():
            vals = []
            for s in SEEDS:
                f = P / f"scenario-1/runs_gru/h{H}/{kind}/s{s}/summary.csv"
                if not f.exists():
                    missing.append(str(f.relative_to(P))); continue
                d = pd.read_csv(f)
                vals.append(d[d.org == org].iloc[-1])
            if not vals:
                continue
            g = pd.DataFrame(vals)
            r = {"horizon_h": H, "client": CL, "method": meth if meth != "FL" else "FedAvg", "n_seeds": len(g)}
            for m in ("mse", "mae", "mape"):
                r[f"LSTM_{m}"] = round(float(lstm[f"{meth}_{m}"]), 3)
                r[f"GRU_{m}"] = round(g[f"test_{m}"].mean(), 3)
                r[f"GRU_{m}_sd"] = round(g[f"test_{m}"].std(ddof=0), 3)
            r["GRU_vs_LSTM_mse_%"] = round((r["GRU_mse"] - r["LSTM_mse"]) / r["LSTM_mse"] * 100, 1)
            rows.append(r)

R = pd.DataFrame(rows)
R.to_csv(P / "thesis/compare_sc1_lstm_gru.csv", index=False)
if missing:
    print(f"missing {len(missing)} GRU summary files, e.g. {missing[:3]}")
pd.set_option("display.width", 200)
print("SC1 test error, LSTM (thesis) vs GRU, mean over seeds. GRU_vs_LSTM_mse_% < 0: GRU lower error\n")
print(R[["horizon_h", "client", "method", "n_seeds", "LSTM_mse", "GRU_mse", "GRU_mse_sd", "GRU_vs_LSTM_mse_%",
         "LSTM_mae", "GRU_mae", "LSTM_mape", "GRU_mape"]].to_string(index=False))

print("\nFL gain over Local, % MSE reduction = (Local - FL) / Local x 100")
for H in HS:
    for CL in ("BMA", "OpenAQ"):
        x = R[(R.horizon_h == H) & (R.client == CL)].set_index("method")
        if {"Local", "FedAvg"} <= set(x.index):
            g = {a: (x.loc["Local", f"{a}_mse"] - x.loc["FedAvg", f"{a}_mse"]) / x.loc["Local", f"{a}_mse"] * 100 for a in ("LSTM", "GRU")}
            print(f"  {H:2d} h {CL:6s}  LSTM {g['LSTM']:+6.1f} %   GRU {g['GRU']:+6.1f} %")
