"""SC1: LSTM (thesis, thesis/table_sc1_sc2.csv) vs GRU (scenario-1/runs_gru) vs Transformer (scenario-1/runs_transformer),
same settings and fixed test data. Test MSE / MAE / MAPE, mean over 4 seeds, for Centralized, Local and FedAvg at
1 / 6 / 24 h. No training.
    python3 -u thesis/compare_sc1_models.py 2>&1 | tee thesis/compare_sc1_models.log
-> thesis/compare_sc1_models.csv
"""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent
SEEDS, HS = (7, 42, 123, 2024), (1, 6, 24)
KIND = {"Centralized": "central", "Local": "local", "FL": "fedavg"}
RUNS = {"GRU": "runs_gru", "TRF": "runs_transformer"}
MODELS = ("LSTM", "GRU", "TRF")

L = pd.read_csv(P / "thesis/table_sc1_sc2.csv").query("scenario == 'SC1'")
rows, missing = [], []
for H in HS:
    for org, CL in (("bma", "BMA"), ("openaq", "OpenAQ")):
        lstm = L[(L.horizon_h == H) & (L.client == CL)].iloc[0]
        for meth, kind in KIND.items():
            r = {"horizon_h": H, "client": CL, "method": meth if meth != "FL" else "FedAvg"}
            for m in ("mse", "mae", "mape"):
                r[f"LSTM_{m}"] = round(float(lstm[f"{meth}_{m}"]), 3)
            for name, d in RUNS.items():
                vals = []
                for s in SEEDS:
                    f = P / f"scenario-1/{d}/h{H}/{kind}/s{s}/summary.csv"
                    if not f.exists():
                        missing.append(str(f.relative_to(P))); continue
                    x = pd.read_csv(f)
                    vals.append(x[x.org == org].iloc[-1])
                g = pd.DataFrame(vals)
                r[f"{name}_n_seeds"] = len(g)
                for m in ("mse", "mae", "mape"):
                    r[f"{name}_{m}"] = round(g[f"test_{m}"].mean(), 3) if len(g) else float("nan")
                    r[f"{name}_{m}_sd"] = round(g[f"test_{m}"].std(ddof=0), 3) if len(g) else float("nan")
            rows.append(r)

R = pd.DataFrame(rows)
R.to_csv(P / "thesis/compare_sc1_models.csv", index=False)
if missing:
    print(f"missing {len(missing)} summary files, e.g. {missing[:3]}")
pd.set_option("display.width", 220)
print("SC1 test MSE, mean over 4 seeds (TRF = Transformer). Lowest per row marked *\n")
for _, r in R.iterrows():
    v = {a: r[f"{a}_mse"] for a in MODELS}
    best = min(v, key=v.get)
    cells = "  ".join(f"{a} {v[a]:8.3f}{'*' if a == best else ' '}" for a in MODELS)
    print(f"  {r.horizon_h:2d} h {r.client:6s} {r.method:11s}  {cells}   TRF sd {r.TRF_mse_sd:.3f}")

print("\nSC1 test MAE / MAPE, mean over 4 seeds")
print(R[["horizon_h", "client", "method"] + [f"{a}_{m}" for m in ("mae", "mape") for a in MODELS]].to_string(index=False))

print("\nFL gain over Local, % MSE reduction = (Local - FedAvg) / Local x 100")
for H in HS:
    for CL in ("BMA", "OpenAQ"):
        x = R[(R.horizon_h == H) & (R.client == CL)].set_index("method")
        g = {a: (x.loc["Local", f"{a}_mse"] - x.loc["FedAvg", f"{a}_mse"]) / x.loc["Local", f"{a}_mse"] * 100 for a in MODELS}
        print(f"  {H:2d} h {CL:6s}  " + "   ".join(f"{a} {g[a]:+7.1f} %" for a in MODELS))
