"""SC3 + SC4, all m = 0..5: test MSE / MAE / MAPE of Local and FedProx (mu = 0.1, fixed from the SC2 1 h tuning),
BMA and OpenAQ, 1 / 6 / 24 h. Per group = mean over 4 seeds; '6-group mean' = mean over the 6 zone groups.
m = 0 (no partner) is the same run for SC3 and SC4. No training.

    cd <project> && python3 -u thesis/make_table_sc3_sc4_all_m.py 2>&1 | tee thesis/table_sc3_sc4_all_m.log
-> thesis/table_sc3_sc4_all_m_groupmean.csv (6-group mean), thesis/table_sc3_sc4_all_m_per_group.csv
"""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent
HS, FL = (1, 6, 24), "FedProx 0.1"
G = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
parts = []
for sc, R in (("SC3", R3), ("SC4", R4)):
    d = pd.concat([M0, R[R.m.between(1, 5)]])
    d = d[d.group.isin(G) & d.method.isin(["Local", FL])].copy()
    d["scenario"] = sc
    parts.append(d)
D = pd.concat(parts)
D["method"] = D.method.replace({FL: "FedProx 0.1"})
cols = ["scenario", "client", "horizon_h", "m", "method", "group", "test_mse", "test_mae", "test_mape"]
PG = D[cols].sort_values(cols[:6])
n = PG.groupby(["scenario", "client", "horizon_h", "m", "method"]).group.nunique()
assert (n == 6).all() and len(n) == 2 * 2 * 3 * 6 * 2, n[n != 6]
PG.round(3).to_csv(P / "thesis/table_sc3_sc4_all_m_per_group.csv", index=False)
GM = PG.groupby(["scenario", "client", "horizon_h", "m", "method"])[["test_mse", "test_mae", "test_mape"]].mean().reset_index()
W = GM.pivot_table(index=["client", "horizon_h", "m"], columns=["scenario", "method"], values=["test_mse", "test_mae", "test_mape"])
W.columns = [f"{s}_{'Local' if me == 'Local' else 'FedProx'}_{v.replace('test_', '')}" for v, s, me in W.columns]
W = W.reset_index()
order = ["client", "horizon_h", "m"] + [f"{s}_{me}_{v}" for v in ("mse", "mae", "mape") for s in ("SC3", "SC4") for me in ("Local", "FedProx")]
W = W[order].sort_values(["client", "horizon_h", "m"])
W.round(3).to_csv(P / "thesis/table_sc3_sc4_all_m_groupmean.csv", index=False)
for met in ("mse", "mae", "mape"):
    print(f"\n===== {met.upper()} (6-group mean)  columns: SC3 Local | SC3 FedProx | SC4 Local | SC4 FedProx")
    for (org, h), x in W.groupby(["client", "horizon_h"], sort=False):
        print(f"--- {org.upper()} {h} h")
        for _, r in x.iterrows():
            print(f"  m={int(r.m)}  " + "  ".join(f"{r[f'{s}_{me}_{met}']:8.2f}" for s in ("SC3", "SC4") for me in ("Local", "FedProx")))
print("\nsaved -> thesis/table_sc3_sc4_all_m_groupmean.csv, thesis/table_sc3_sc4_all_m_per_group.csv")
