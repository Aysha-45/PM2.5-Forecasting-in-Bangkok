"""LaTeX longtables: SC3 and SC4, test MSE per zone group, m = 0..5, FedProx (mu=0.1) and Local, 1/6/24 h,
BMA and OpenAQ. Lower of the pair in bold. From thesis/table_sc3_sc4_all_m_per_group.csv (4-seed mean). No training.
    python3 -u thesis/make_table_sc3_sc4_groups_tex.py 2>&1 | tee thesis/table_sc3_sc4_groups_all_m.log
"""
from pathlib import Path
import pandas as pd
P = Path(__file__).resolve().parent
T = pd.read_csv(P / "table_sc3_sc4_all_m_per_group.csv")
T = T.pivot_table(index=["scenario", "client", "horizon_h", "group", "m"], columns="method", values="test_mse")
G = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
SH = dict(zip(G, ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]))
DESC = {"SC3": "most correlated (Pearson) partner groups", "SC4": "nearest partner groups (centroid distance)"}
out = []
for sc in ("SC3", "SC4"):
    n = sc[-1]
    out += [r"\begin{small}", r"\setlength{\tabcolsep}{3pt}",
            r"\begin{longtable}{lll" + "cc" * 6 + "}",
            rf"\caption{{Test MSE ($(\mu\mathrm{{g}}/\mathrm{{m}}^{{3}})^{{2}}$) of FedProx ($\mu=0.1$, FP) and Local training (L) for each zone group and number of partner groups $m$ in Scenario~{n} ({DESC[sc]}), averaged over four random seeds. The lower value of each pair is shown in bold.}}",
            rf"\label{{tab:sc{n}_groups_all_m}}\\", r"\hline",
            r"Client & H & Zone group & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$m={m}$}}" for m in range(6)) + r" \\",
            r" & & & " + " & ".join(["FP & L"] * 6) + r" \\", r"\hline", r"\endfirsthead",
            r"\hline", r"Client & H & Zone group & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$m={m}$}}" for m in range(6)) + r" \\",
            r" & & & " + " & ".join(["FP & L"] * 6) + r" \\", r"\hline", r"\endhead", r"\hline", r"\endfoot"]
    for org, cl in (("bma", "BMA"), ("openaq", "OpenAQ")):
        for H in (1, 6, 24):
            for k, g in enumerate(G):
                cells = []
                for m in range(6):
                    fp, lo = T.loc[(sc, org, H, g, m), "FedProx 0.1"], T.loc[(sc, org, H, g, m), "Local"]
                    f, l = f"{fp:.2f}", f"{lo:.2f}"
                    cells += ([rf"\textbf{{{f}}}", l] if fp < lo else [f, rf"\textbf{{{l}}}"])
                out.append(f"{cl if k == 0 and H == 1 else ''} & {str(H) + ' h' if k == 0 else ''} & {SH[g]} & " + " & ".join(cells) + r" \\")
            out.append(r"\hline")
    out += [r"\end{longtable}", r"\end{small}", ""]
F = P / "table_sc3_sc4_groups_all_m.tex"; F.write_text("\n".join(out)); print("saved ->", F, len(out), "lines")
