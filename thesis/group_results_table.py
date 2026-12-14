"""SC3 and SC4 per district group (all six groups): MSE / MAE / MAPE of Local and FedProx (mu 0.1) at 1 / 6 / 24 h,
mean over the group's zones per seed, then over 4 seeds. Same files and reading as thesis/final_results_table.py. No training.
    cd <project> && python3 -u thesis/group_results_table.py 2>&1 | tee thesis/group_results_table.log
-> thesis/group_results_table.csv
"""
import numpy as np, pandas as pd
Z = pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone")
GROUPS = ["Central Bangkok", "Northern Bangkok", "Eastern Bangkok", "Southern Bangkok", "Northern Thonburi", "Southern Thonburi"]
SEEDS = ("7", "42", "123", "2024")
def std(d, z): return d.set_index(z)[["test_mse", "test_mae", "test_mape"]].set_axis(["mse", "mae", "mape"], axis=1)
R3, C3, O3 = "scenario-3/sc3_xm_fixed/runs/", "scenario-3/central_bangkok/fixed_test/xm8/runs/", "scenario-3/central_bangkok/sc3_central_runs/"
R4 = "scenario-4/sc4_run/runs/"
def sc3(h, org, s, m):
    if m == "local":
        t = "" if h == 1 else f"_h{h}"
        c = C3 + f"h{h}/local_s{s}_openaq/openaq_local_per_district_mae.csv" if org == "openaq" else \
            O3 + f"local_xm8{t}_h16b32_a0.001_p0.1_adam_s{s}/bma_local_per_district_mae.csv"
        return pd.concat([std(pd.read_csv(p), "district") for p in (R3 + f"h{h}/local_s{s}_{org}/{org}_local_per_district_mae.csv", c)])
    d = pd.concat([pd.read_csv(p) for p in (R3 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv",
                                            C3 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv")])
    return std(d[d.org == org], "location")
def sc4(h, org, s, m):
    if m == "local": return std(pd.read_csv(R4 + f"h{h}/local_s{s}_{org}/{org}_local_per_district_mae.csv"), "district")
    d = pd.read_csv(R4 + f"h{h}/fl_s{s}_mu{m}/per_location_fedavg_summary.csv"); return std(d[d.org == org], "location")
rows = []
for sc, f in (("SC3", sc3), ("SC4", sc4)):
    for h in (1, 6, 24):
        for org in ("bma", "openaq"):
            for m in ("local", "0", "0.01", "0.1", "1.0"):
                full = [f(h, org, s, m) for s in SEEDS]
                assert all(len(x) == 50 for x in full)
                for g in GROUPS:
                    zs = list(Z.index[Z.group == g]); fr = [x.loc[zs] for x in full]
                    rows.append({"scenario": sc, "group": g, "zones": len(zs), "horizon_h": h, "client": org,
                                 "method": {"local": "Local", "0": "FedAvg"}.get(m, f"FedProx {m}"),
                                 **{c: float(np.mean([x[c].mean() for x in fr])) for c in ("mse", "mae", "mape")}})
R = pd.DataFrame(rows); R.to_csv("thesis/group_results_table.csv", index=False)
print(R.pivot_table(index=["scenario", "group", "horizon_h", "method"], columns="client", values=["mse", "mae", "mape"]).round(2).to_string())
