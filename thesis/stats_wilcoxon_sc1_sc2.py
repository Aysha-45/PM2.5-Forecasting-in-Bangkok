"""Paired Wilcoxon signed-rank test, Local vs FL (LSTM, thesis results), SC1 and SC2, 1 / 6 / 24 h, BMA and OpenAQ,
MSE and MAE. Same sources and same FL setting as thesis/table_sc1_sc2.csv (SC1 FedAvg, SC2 FedProx mu = 0.1). No training.
  SC1: pairs = the 4 seeds (Local seed s vs FedAvg seed s). With n = 4 the smallest possible two-sided p is 0.125,
       so SC1 can never reach p < 0.05 with this test; the sign count (k/4 seeds) is reported with it.
  SC2: pairs = the 50 zones (zone error = mean over the 4 seeds, Local vs FedProx in the same zone).
Two-sided test; also the number of pairs where FL has the lower error and the median difference (FL - Local).
    cd <project> && python3 -u thesis/stats_wilcoxon_sc1_sc2.py 2>&1 | tee thesis/stats_wilcoxon_sc1_sc2.log
-> thesis/stats_wilcoxon_sc1_sc2.csv
"""
from pathlib import Path
import pandas as pd
from scipy.stats import wilcoxon

P = Path(__file__).resolve().parent.parent
SEEDS = (7, 42, 123, 2024)
ORGS = (("bma", "BMA"), ("openaq", "OpenAQ"))


def sc1(H, org):  # -> DataFrame seed x (Local_mse, FL_mse, Local_mae, FL_mae)
    if H == 1:
        T = pd.read_csv(P / "sc1_fixed_test/table_metrics_per_seed.csv", dtype={"mu": str})
        T = T[T.org == org]
        a = T[T.method == "local"].set_index("seed")[["mse", "mae"]]
        b = T[(T.method == "FedAvg") & (T.mu == "0")].set_index("seed")[["mse", "mae"]]
    else:
        E = pd.read_csv(P / f"sc1_fixed_test/eval_h{H}_per_seed.csv")
        E = E[E.org == org]
        a = E[E.method == "Local"].set_index("seed")[["new_mse", "new_mae"]].set_axis(["mse", "mae"], axis=1)
        b = E[E.method == "FedAvg mu=0"].set_index("seed")[["new_mse", "new_mae"]].set_axis(["mse", "mae"], axis=1)
    assert len(a) == len(b) == 4
    return a.add_prefix("Local_").join(b.add_prefix("FL_"))


def sc2(H, org):  # -> DataFrame zone x (Local_*, FL_*), zone value = mean over the 4 seeds
    F = P / "scenario-2/sc2_fixed_test"
    if H == 1:
        T = pd.read_csv(F / "table_metrics_per_zone_seed.csv", dtype={"mu": str})
        T = T[T.org == org]
        a = T[T.method == "local"]
        b = T[(T.method == "FedProx") & (T.mu == "0.1")]
        assert len(a) == len(b) == 200
        a = a.groupby("zone")[["mse", "mae"]].mean(); b = b.groupby("zone")[["mse", "mae"]].mean()
    else:
        D = F / f"horizons/h{H}"
        a = pd.concat([pd.read_csv(D / f"local_s{s}_{org}/{org}_local_per_district_mae.csv").rename(columns={"district": "zone"})
                       for s in SEEDS])
        b = pd.concat([pd.read_csv(D / f"fl_s{s}_mu0.1/per_location_fedavg_summary.csv").query("org == @org")
                       .rename(columns={"location": "zone"}) for s in SEEDS])
        assert len(a) == len(b) == 200
        a = a.groupby("zone")[["test_mse", "test_mae"]].mean().set_axis(["mse", "mae"], axis=1)
        b = b.groupby("zone")[["test_mse", "test_mae"]].mean().set_axis(["mse", "mae"], axis=1)
    j = a.add_prefix("Local_").join(b.add_prefix("FL_"), how="inner")
    assert len(j) == 50, len(j)
    return j


rows = []
for sc, fn, fl in (("SC1", sc1, "FedAvg"), ("SC2", sc2, "FedProx 0.1")):
    for H in (1, 6, 24):
        for org, CL in ORGS:
            d = fn(H, org)
            for m in ("mse", "mae"):
                x, y = d[f"Local_{m}"], d[f"FL_{m}"]
                p = wilcoxon(y, x, alternative="two-sided").pvalue
                rows.append({"scenario": sc, "horizon_h": H, "client": CL, "fl": fl, "metric": m.upper(), "n_pairs": len(d),
                             "Local_mean": round(x.mean(), 3), "FL_mean": round(y.mean(), 3),
                             "FL_lower": int((y < x).sum()), "median_diff_FL_minus_Local": round((y - x).median(), 3),
                             "p_value": p, "sig_0.05": "yes" if p < 0.05 else "no"})

R = pd.DataFrame(rows)
R.to_csv(P / "thesis/stats_wilcoxon_sc1_sc2.csv", index=False)
pd.set_option("display.width", 220)
out = R.copy(); out["p_value"] = out.p_value.map(lambda v: f"{v:.2g}" if v < 0.001 else f"{v:.3f}")
out["FL_lower"] = out.FL_lower.astype(str) + "/" + out.n_pairs.astype(str)
print("Paired Wilcoxon signed-rank (two-sided), Local vs FL, LSTM. SC1 pairs = 4 seeds (min possible p = 0.125); "
      "SC2 pairs = 50 zones (4-seed mean).\n")
for met in ("MSE", "MAE"):
    print(f"===== {met}")
    print(out[out.metric == met].drop(columns=["metric", "n_pairs"]).to_string(index=False), "\n")
print("saved ->", P / "thesis/stats_wilcoxon_sc1_sc2.csv")
