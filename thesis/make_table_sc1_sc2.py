"""Final table SC1 + SC2 in one: test MSE / MAE / MAPE of Centralized, Local and FL at 1 / 6 / 24 h, BMA and OpenAQ.
FL = the setting fixed from the 1 h tuning: SC1 FedAvg (mu = 0), SC2 FedProx (mu = 0.1). Mean over 4 seeds
(SC2: and over the 50 zones). Bold = lowest MSE in the row (LaTeX). No training.
  Local / FL / 1 h Centralized : thesis/final_results_table.csv
  SC1 6 / 24 h Centralized     : sc1_fixed_test/central_h32_b32_d0.1_lr0.001_h{H}/s{seed}/summary.csv (test_*)
  SC2 6 / 24 h Centralized     : scenario-2/sc2_fixed_test/horizons/h{H}/central_s{seed}_{org}/{org}_local_per_district_mae.csv

    cd <project> && python3 -u thesis/make_table_sc1_sc2.py 2>&1 | tee thesis/table_sc1_sc2.log
-> thesis/table_sc1_sc2.{csv,tex}
"""
from pathlib import Path
import pandas as pd

P = Path(__file__).resolve().parent.parent
SEEDS, HS, ORGS = (7, 42, 123, 2024), (1, 6, 24), (("bma", "BMA"), ("openaq", "OpenAQ"))
FL = {"SC1": ("FedAvg", "FedAvg ($\\mu$ = 0)"), "SC2": ("FedProx 0.1", "FedProx ($\\mu$ = 0.1)")}
T = pd.read_csv(P / "thesis/final_results_table.csv")


def central(sc, H, org):
    if H == 1:
        r = T[(T.scenario == sc) & (T.horizon_h == 1) & (T.client == org) & (T.method == "Centralized")]
        assert len(r) == 1; r = r.iloc[0]
        return r.mse, r.mae, r.mape
    if sc == "SC1":
        d = pd.concat([pd.read_csv(P / f"sc1_fixed_test/central_h32_b32_d0.1_lr0.001_h{H}/s{s}/summary.csv") for s in SEEDS])
        d = d[d.org == org]; assert len(d) == 4
    else:
        d = pd.concat([pd.read_csv(P / f"scenario-2/sc2_fixed_test/horizons/h{H}/central_s{s}_{org}/{org}_local_per_district_mae.csv")
                       for s in SEEDS]); assert len(d) == 200
    return d.test_mse.mean(), d.test_mae.mean(), d.test_mape.mean()


rows = []
for sc in ("SC1", "SC2"):
    for H in HS:
        for org, lab in ORGS:
            r = {"scenario": sc, "horizon_h": H, "client": lab}
            for key, meth in (("Centralized", None), ("Local", "Local"), ("FL", FL[sc][0])):
                if meth is None:
                    v = central(sc, H, org)
                else:
                    t = T[(T.scenario == sc) & (T.horizon_h == H) & (T.client == org) & (T.method == meth)]
                    assert len(t) == 1, (sc, H, org, meth); v = (t.mse.iloc[0], t.mae.iloc[0], t.mape.iloc[0])
                r.update({f"{key}_mse": v[0], f"{key}_mae": v[1], f"{key}_mape": v[2]})
            r["fl_method"] = FL[sc][0]; rows.append(r)
D = pd.DataFrame(rows)
D.round(3).to_csv(P / "thesis/table_sc1_sc2.csv", index=False)
pd.set_option("display.width", 250)
print(D.round(2).to_string(index=False))

M = ("Centralized", "Local", "FL")
L = [r"\begin{table*}[t]", r"\centering",
     r"\caption{Test error of Centralized, Local and federated learning (FL) for the city-wide average (SC1) and the 50 zones (SC2). "
     r"FL is FedAvg ($\mu$ = 0) in SC1 and FedProx ($\mu$ = 0.1) in SC2, both fixed from the 1-hour tuning. "
     r"MSE in ($\mu$g/m$^3$)$^2$, MAE in $\mu$g/m$^3$, MAPE in \%; mean over 4 seeds (SC2: and over the 50 zones). Bold: lowest MSE in the row.}",
     r"\label{tab:sc1_sc2}", r"\small", r"\begin{tabular}{lll" + "rrr" * 3 + "}", r"\toprule",
     r" & & & \multicolumn{3}{c}{Centralized} & \multicolumn{3}{c}{Local} & \multicolumn{3}{c}{FL} \\",
     r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-12}",
     r"Scenario & Horizon & Client & MSE & MAE & MAPE & MSE & MAE & MAPE & MSE & MAE & MAPE \\", r"\midrule"]
for i, r in D.iterrows():
    best = min(M, key=lambda k: r[f"{k}_mse"])
    cells = []
    for k in M:
        mse = f"{r[f'{k}_mse']:.2f}"
        cells += [rf"\textbf{{{mse}}}" if k == best else mse, f"{r[f'{k}_mae']:.2f}", f"{r[f'{k}_mape']:.2f}"]
    first = r.scenario + (f" ({FL[r.scenario][1]})" if False else "")
    L.append(f"{r.scenario if (i % 6 == 0) else ''} & {str(r.horizon_h) + ' h' if i % 2 == 0 else ''} & {r.client} & " + " & ".join(cells) + r" \\")
    if i == 5:
        L.append(r"\midrule")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(P / "thesis/table_sc1_sc2.tex").write_text("\n".join(L) + "\n")
print("saved ->", P / "thesis/table_sc1_sc2.csv", "and .tex")
