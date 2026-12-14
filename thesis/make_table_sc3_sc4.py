"""SC3 + SC4 in ONE compact table: 6-group mean test error (each group = mean over 4 seeds), Local and FedProx
(mu = 0.1, fixed from the SC2 1 h tuning) at m = 0 (no partner, shared by SC3 and SC4) and m = 1 (SC3: most correlated
group, SC4: nearest group). Rows = 1 / 6 / 24 h x BMA / OpenAQ. All three metrics in the CSV; MSE in the summary table.

    cd <project> && python3 -u thesis/make_table_sc3_sc4.py 2>&1 | tee thesis/table_sc3_sc4.log
-> thesis/table_sc3_sc4.csv (MSE, MAE, MAPE), thesis/table_sc3_sc4_mse.tex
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
SRC = {"m0": (M0, 0), "SC3": (R3, 1), "SC4": (R4, 1)}
rows = []
for h in HS:
    for org, lab in (("bma", "BMA"), ("openaq", "OpenAQ")):
        r = {"horizon_h": h, "client": lab}
        for key, (R, m) in SRC.items():
            for meth, mk in (("Local", "Local"), (FL, "FedProx")):
                d = R[(R.horizon_h == h) & (R.client == org) & (R.m == m) & (R.method == meth) & R.group.isin(G)]
                assert len(d) == 6, (h, org, key, meth, len(d))
                for met in ("mse", "mae", "mape"):
                    r[f"{key}_{mk}_{met}"] = d[f"test_{met}"].mean()
        rows.append(r)
D = pd.DataFrame(rows)
D.round(3).to_csv(P / "thesis/table_sc3_sc4.csv", index=False)
C = [f"{k}_{mk}" for k in SRC for mk in ("Local", "FedProx")]
for met in ("mse", "mae", "mape"):
    print(f"\n{met.upper()}  (cols: m0 Local, m0 FedProx, SC3 Local, SC3 FedProx, SC4 Local, SC4 FedProx)")
    for _, r in D.iterrows():
        print(f"{r.horizon_h:>2} h {r.client:7s} " + "  ".join(f"{r[c + '_' + met]:7.2f}" for c in C))
L = [r"\begin{table}[t]", r"\centering",
     r"\caption{Group-level forecasting (SC3 and SC4): test MSE (($\mu$g/m$^3$)$^2$), mean over the 6 zone groups and 4 seeds. "
     r"FedProx $\mu$ = 0.1. m = 0: no partner group (same runs for SC3 and SC4); m = 1: one partner group, the most correlated (SC3) "
     r"or the nearest (SC4). Bold: lowest MSE in the row.}", r"\label{tab:sc3_sc4}", r"\small",
     r"\begin{tabular}{ll" + "rr" * 3 + "}", r"\toprule",
     r" & & \multicolumn{2}{c}{m = 0} & \multicolumn{2}{c}{SC3, m = 1} & \multicolumn{2}{c}{SC4, m = 1} \\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
     r"Horizon & Client & Local & FedProx & Local & FedProx & Local & FedProx \\", r"\midrule"]
for i, r in D.iterrows():
    v = [r[c + "_mse"] for c in C]; b = min(range(6), key=lambda k: v[k])
    L.append(f"{str(r.horizon_h) + ' h' if i % 2 == 0 else ''} & {r.client} & " +
             " & ".join(rf"\textbf{{{x:.2f}}}" if k == b else f"{x:.2f}" for k, x in enumerate(v)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
(P / "thesis/table_sc3_sc4_mse.tex").write_text("\n".join(L) + "\n")
print("\nsaved -> thesis/table_sc3_sc4.csv, thesis/table_sc3_sc4_mse.tex")
