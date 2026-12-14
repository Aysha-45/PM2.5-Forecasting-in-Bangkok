"""Statistical tests for the SC3 / SC4 story. Group level, per seed, BMA and OpenAQ.
Unit of pairing = (district group, seed): 6 groups x 4 seeds = 24 pairs. FL = FedProx with the mu taken from SC2
(0.01 at 1 h / 6 h, 0.1 at 24 h). Error = test MAE (default) or MSE. No training; per-seed result files only.
  A  partners vs none : error(m = 0) vs mean error over m = 1..5, same method   -> Wilcoxon signed-rank (two-sided)
  B  how many partners: error at m = 1, 2, 3, 4, 5 (blocks = group x seed)       -> Friedman test
  C  federation       : Local vs FL at the same m (m = 0, and mean over m = 1..5) -> Wilcoxon signed-rank
Reported: median % change over the 24 pairs, pairs improved, p-value. m = 0 runs: sc3_new/sc3_new_m0_h*/ (shared by
SC3 and SC4).

    cd <project> && python3 -u sc3_sc4_new_compare/stats_partner_effect.py --metric mae 2>&1 | tee sc3_sc4_new_compare/stats_partner_effect_mae.log
-> sc3_sc4_new_compare/stats_partner_effect_{metric}.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser(); _p.add_argument("--metric", default="mae", choices=("mae", "mse"))
a = _p.parse_args()
COL, HS, SEEDS = f"test_{a.metric}", (1, 6, 24), (7, 42, 123, 2024)
MU = {1: "0.01", 6: "0.01", 24: "0.1"}


def run_dir(sc, h, m):
    if m == 0:
        return P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    return (P / f"sc3_new/sc3_new_runs_h{h}/runs/sc3_m{m}/h{h}") if sc == "SC3" else (P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h{h}")


def load(sc, h, m, org, meth):
    """-> Series indexed by (group, seed)"""
    R, out = run_dir(sc, h, m), {}
    for s in SEEDS:
        if meth == "Local":
            t = pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").set_index("district")[COL]
        else:
            t = pd.read_csv(R / f"fl_s{s}_mu{MU[h]}" / "per_location_fedavg_summary.csv")
            t = t[t.org == org].set_index("location")[COL]
        assert len(t) == 6, (sc, h, m, org, meth, s)
        out.update({(g, s): v for g, v in t.items()})
    return pd.Series(out).sort_index()


def wil(before, after):
    """% change (positive = after is better), pairs improved, Wilcoxon p"""
    pct = 100 * (before - after) / before
    p = stats.wilcoxon(before, after).pvalue
    return float(np.median(pct)), int((after < before).sum()), len(pct), float(p)


star = lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
rows = []
for org in ("bma", "openaq"):
    print(f"\n================ {org.upper()} ({a.metric.upper()}, 24 pairs = 6 groups x 4 seeds; + = better) ================")
    for sc in ("SC3", "SC4"):
        for meth in ("Local", "FL"):
            for h in HS:
                E = {m: load(sc, h, m, org, meth) for m in range(6)}
                part = pd.concat([E[m] for m in range(1, 6)], axis=1).mean(axis=1)
                mA, nA, N, pA = wil(E[0], part)
                fr = stats.friedmanchisquare(*[E[m].values for m in range(1, 6)])
                best_m = int(np.argmin([E[m].mean() for m in range(1, 6)]) + 1)
                spread = 100 * (max(E[m].mean() for m in range(1, 6)) - min(E[m].mean() for m in range(1, 6))) / E[0].mean()
                print(f"{sc} {meth:5s} {h:2d} h | A partners vs none: {mA:+5.1f} %, {nA:2d}/{N} better, p = {pA:.4f} {star(pA):4s} | "
                      f"B among m = 1..5: spread {spread:4.1f} % (lowest m = {best_m}), Friedman p = {fr.pvalue:.3f} {star(fr.pvalue)}")
                rows.append({"client": org, "scenario": sc, "method": meth, "horizon_h": h, "test": "A partners (m1-5) vs m0",
                             "median_pct": round(mA, 2), "pairs_better": nA, "pairs": N, "p": pA})
                rows.append({"client": org, "scenario": sc, "method": meth, "horizon_h": h, "test": "B Friedman m1..m5",
                             "spread_pct": round(spread, 2), "lowest_m": best_m, "p": fr.pvalue})
    for sc in ("SC3", "SC4"):
        for h in HS:
            L0, F0 = load(sc, h, 0, org, "Local"), load(sc, h, 0, org, "FL")
            Lm = pd.concat([load(sc, h, m, org, "Local") for m in range(1, 6)], axis=1).mean(axis=1)
            Fm = pd.concat([load(sc, h, m, org, "FL") for m in range(1, 6)], axis=1).mean(axis=1)
            c0, cm = wil(L0, F0), wil(Lm, Fm)
            if sc == "SC3" or True:
                print(f"{sc} C FL vs Local {h:2d} h | m = 0: {c0[0]:+5.1f} %, {c0[1]:2d}/24 better, p = {c0[3]:.4f} {star(c0[3]):4s} | "
                      f"m = 1..5: {cm[0]:+5.1f} %, {cm[1]:2d}/24 better, p = {cm[3]:.4f} {star(cm[3])}")
            for lab, c in (("C FL vs Local at m0", c0), ("C FL vs Local over m1-5", cm)):
                rows.append({"client": org, "scenario": sc, "method": "FL vs Local", "horizon_h": h, "test": lab,
                             "median_pct": round(c[0], 2), "pairs_better": c[1], "pairs": c[2], "p": c[3]})
OUT = P / "sc3_sc4_new_compare" / f"stats_partner_effect_{a.metric}.csv"
pd.DataFrame(rows).to_csv(OUT, index=False)
print("\n* p < 0.05, ** p < 0.01, *** p < 0.001, n.s. = not significant.  saved ->", OUT)
