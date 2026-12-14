"""Proof test for 'the first partner group matters, more partner groups do not'. Group level, MSE (default),
Local and FedProx mu = 0.1 (fixed from the SC2 1 h tuning). Pairs = 6 district groups x 4 seeds = 24.
  STEP 1   : m = 1 vs m = 0          (does the first partner group change the error?)
  MORE     : m = k vs m = 1, k = 2..5 (do further partner groups change it beyond the first?)
Wilcoxon signed-rank (two-sided); Holm correction over all tests of the run. Reported: median % change over the 24
pairs (- = lower error), pairs improved (of 24), Holm-adjusted p, verdict (lower / higher / n.s.). No training.

    cd <project> && python3 -u sc3_sc4_new_compare/stats_first_partner.py --scenarios SC3,SC4 \
        2>&1 | tee sc3_sc4_new_compare/stats_first_partner_mse_mu0.1.log
-> sc3_sc4_new_compare/stats_first_partner_{metric}_mu{mu}_{scenarios}.csv
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--metric", default="mse", choices=("mse", "mae"))
_p.add_argument("--mu", default="0.1")
_p.add_argument("--scenarios", default="SC3,SC4")
a = _p.parse_args()
COL, SEEDS, HS = f"test_{a.metric}", (7, 42, 123, 2024), (1, 6, 24)
SCS = a.scenarios.split(",")


def run_dir(sc, h, m):
    if m == 0:
        return P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    return (P / f"sc3_new/sc3_new_runs_h{h}/runs/sc3_m{m}/h{h}") if sc == "SC3" else (P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h{h}")


_c = {}
def err(sc, h, m, org, meth):
    k = ("m0" if m == 0 else sc, h, m, org, meth)
    if k not in _c:
        R, out = run_dir(sc, h, m), {}
        for s in SEEDS:
            if meth == "Local":
                t = pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").set_index("district")[COL]
            else:
                t = pd.read_csv(R / f"fl_s{s}_mu{a.mu}" / "per_location_fedavg_summary.csv")
                t = t[t.org == org].set_index("location")[COL]
            assert len(t) == 6, k
            out.update({(g, s): float(v) for g, v in t.items()})
        _c[k] = pd.Series(out).sort_index(); assert len(_c[k]) == 24, k
    return _c[k]


rows = []
for sc in SCS:
    for org in ("bma", "openaq"):
        for h in HS:
            for meth in ("Local", "FedProx"):
                e1 = err(sc, h, 1, org, meth)
                for lab, base, new, m in [("STEP1 m1 vs m0", err(sc, h, 0, org, meth), e1, 1)] + \
                        [(f"MORE m{k} vs m1", e1, err(sc, h, k, org, meth), k) for k in range(2, 6)]:
                    pct = 100 * (new - base) / base
                    rows.append(dict(scenario=sc, client=org, horizon_h=h, method=meth, test=lab, m=m,
                                     median_pct=float(np.median(pct)), pairs_lower=int((new < base).sum()),
                                     p=float(stats.wilcoxon(base, new).pvalue)))
T = pd.DataFrame(rows)
p = T.p.values; o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
for r, i in enumerate(o):
    run = max(run, (n - r) * p[i]); adj[i] = min(run, 1.0)
T["p_holm"] = adj
T["verdict"] = np.where(T.p_holm < 0.05, np.where(T.median_pct < 0, "LOWER", "HIGHER"), "n.s.")
OUT = P / "sc3_sc4_new_compare" / f"stats_first_partner_{a.metric}_mu{a.mu}_{'-'.join(SCS)}.csv"
T.round(5).to_csv(OUT, index=False)
print(f"{a.metric.upper()}, Local and FedProx mu={a.mu}; 24 pairs (6 groups x 4 seeds); Wilcoxon, Holm over {n} tests\n")
for (sc, org, h, meth), d in T.groupby(["scenario", "client", "horizon_h", "method"], sort=False):
    s1 = d[d.m == 1].iloc[0]; mo = d[d.m > 1]
    print(f"{sc} {org:6s} {h:2d} h {meth:7s} | STEP m0->m1: {s1.median_pct:+6.1f}% {s1.pairs_lower:2d}/24 lower "
          f"p={s1.p_holm:.3g} {s1.verdict:6s} | MORE m1->m2..5: " +
          " ".join(f"{r.median_pct:+5.1f}%({r.verdict[0] if r.verdict != 'n.s.' else '.'})" for r in mo.itertuples()))
print("\nverdict counts:")
print(T.assign(kind=np.where(T.m == 1, "STEP m0->m1", "MORE m1->mk")).groupby(["kind", "client", "horizon_h"])
      .verdict.value_counts().unstack(fill_value=0).to_string())
print("saved ->", OUT)
