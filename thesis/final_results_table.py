"""Final results table: SC1-SC4, BMA / OpenAQ, MSE / MAE / MAPE, Local + FedAvg + FedProx (mu 0.01 / 0.1 / 1.0)
(+ Centralized where a run exists), 1 h / 6 h / 24 h, fixed test data, final epoch / round, mean over 4 seeds
(zone scenarios: mean over the 50 zones per seed, then over seeds). Saved results only, no training.
  SC1 : sc1_fixed_test/table_metrics_per_seed.csv (1 h), eval_h{6,24}_per_seed.csv (new_*)
  SC2 : scenario-2/sc2_fixed_test/table_metrics_per_zone_seed.csv (1 h), horizons/h{6,24}/ (original 6 h runs)
  SC3 : scenario-3 sc3_xm_fixed/runs + central_bangkok/... (as sc3_xm_fixed/results.py)
  SC4 : scenario-4/sc4_run/runs
    cd <project> && python3 -u thesis/final_results_table.py 2>&1 | tee thesis/final_results_table.log
-> thesis/final_results_table.csv
"""
import glob
import numpy as np, pandas as pd
SEEDS = ("7", "42", "123", "2024"); MUS = ("0", "0.01", "0.1", "1.0")
NAME = {"local": "Local", "0": "FedAvg", "0.01": "FedProx 0.01", "0.1": "FedProx 0.1", "1.0": "FedProx 1.0", "central": "Centralized"}
rows = []
def add(sc, h, org, m, mse, mae, mape):
    rows.append({"scenario": sc, "horizon_h": h, "client": org, "method": NAME[m], "mse": mse, "mae": mae, "mape": mape})

# ---- SC1
T = pd.read_csv("sc1_fixed_test/table_metrics_per_seed.csv", dtype={"mu": str})
for org in ("bma", "openaq"):
    for m in ("local", "central") + MUS:
        if m in ("local", "central"):
            t = T[(T.org == org) & (T.method == {"local": "local", "central": "centralized"}[m])]
        else:
            t = T[(T.org == org) & (T.method == ("FedAvg" if m == "0" else "FedProx")) & (T.mu == m)]
        assert len(t) == 4, (org, m, len(t)); add("SC1", 1, org, m, t.mse.mean(), t.mae.mean(), t.mape.mean())
    for h in (6, 24):
        E = pd.read_csv(f"sc1_fixed_test/eval_h{h}_per_seed.csv")
        for m in ("local",) + MUS:
            meth = "Local" if m == "local" else ("FedAvg mu=0" if m == "0" else f"FedProx mu={m}")
            t = E[(E.org == org) & (E.method == meth)]; assert len(t) == 4
            add("SC1", h, org, m, t.new_mse.mean(), t.new_mae.mean(), t.new_mape.mean())

# ---- zone scenarios: per-seed zone means, then mean over seeds
def zone_avg(frames):
    assert len(frames) == 4 and all(len(f) == 50 for f in frames), [len(f) for f in frames]
    return [float(np.mean([f[c].mean() for f in frames])) for c in ("mse", "mae", "mape")]
def std(d, z):   # -> DataFrame zone x (mse, mae, mape)
    return d.set_index(z)[["test_mse", "test_mae", "test_mape"]].set_axis(["mse", "mae", "mape"], axis=1)

# SC2
F = "scenario-2/sc2_fixed_test/"
T2 = pd.read_csv(F + "table_metrics_per_zone_seed.csv", dtype={"mu": str})
for org in ("bma", "openaq"):
    for m in ("local", "central") + MUS:
        if m == "local": t = T2[(T2.org == org) & (T2.method == "local")]
        elif m == "central": t = T2[(T2.org == org) & (T2.method == "centralized")]
        else: t = T2[(T2.org == org) & (T2.method == ("FedAvg" if m == "0" else "FedProx")) & (T2.mu == m)]
        if len(t) == 0: continue
        add("SC2", 1, org, m, *zone_avg([g for _, g in t.groupby("seed")]))
    for h in (6, 24):
        D = F + f"horizons/h{h}/"
        add("SC2", h, org, "local", *zone_avg([std(pd.read_csv(D + f"local_s{s}_{org}/{org}_local_per_district_mae.csv"), "district") for s in SEEDS]))
        for m in MUS:
            fr = []
            for s in SEEDS:
                d = pd.read_csv(D + f"fl_s{s}_mu{m}/per_location_fedavg_summary.csv"); fr.append(std(d[d.org == org], "location"))
            add("SC2", h, org, m, *zone_avg(fr))

# SC3
R3, C3, O3 = "scenario-3/sc3_xm_fixed/runs/", "scenario-3/central_bangkok/fixed_test/xm8/runs/", "scenario-3/central_bangkok/sc3_central_runs/"
def sc3(h, org, s, m):
    if m == "local":
        t = "" if h == 1 else f"_h{h}"
        c = C3 + f"h{h}/local_s{s}_openaq/openaq_local_per_district_mae.csv" if org == "openaq" else \
            O3 + f"local_xm8{t}_h16b32_a0.001_p0.1_adam_s{s}/bma_local_per_district_mae.csv"
        return pd.concat([std(pd.read_csv(p), "district") for p in (R3 + f"h{h}/local_s{s}_{org}/{org}_local_per_district_mae.csv", c)])
    d = pd.concat([pd.read_csv(p) for p in (R3 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv",
                                            C3 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv")])
    return std(d[d.org == org], "location")
# SC4
R4 = "scenario-4/sc4_run/runs/"
def sc4(h, org, s, m):
    if m == "local":
        return std(pd.read_csv(R4 + f"h{h}/local_s{s}_{org}/{org}_local_per_district_mae.csv"), "district")
    d = pd.read_csv(R4 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv"); return std(d[d.org == org], "location")
for sc, f in (("SC3", sc3), ("SC4", sc4)):
    for org in ("bma", "openaq"):
        for h in (1, 6, 24):
            for m in ("local",) + MUS:
                add(sc, h, org, m, *zone_avg([f(h, org, s, m) for s in SEEDS]))

R = pd.DataFrame(rows); R.to_csv("thesis/final_results_table.csv", index=False)
pd.set_option("display.width", 200)
for sc in ("SC1", "SC2", "SC3", "SC4"):
    P = R[R.scenario == sc].pivot_table(index=["horizon_h", "method"], columns="client", values=["mse", "mae", "mape"])
    print(f"\n=== {sc}\n" + P.round(2).to_string())
print("\nsaved -> thesis/final_results_table.csv")
