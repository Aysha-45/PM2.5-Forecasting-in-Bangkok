"""Does collaboration improve PM2.5 forecasts? Statistical evidence for SC3 / SC4 (group level): when it helps, when it does not, when it hurts. No training; per-seed result files only.

Two kinds of collaboration, each tested separately:
  N  neighbour zones   : m = k (k = 1..5 partner groups added) vs m = 0 (no partners), SAME method (Local, and FL)
  O  other organisation: FL (BMA + OpenAQ train one model) vs Local (each client alone), at the SAME m (0..5)
Pairs: 6 district groups x 4 seeds = 24 (the same group and seed under both settings). Per test:
  median % change in error over the 24 pairs (+ = collaboration lowers the error), pairs improved (of 24),
  Wilcoxon signed-rank p (two-sided), Holm-adjusted p over ALL tests of that family (N or O) and metric.
Verdict: HELPS (adjusted p < 0.05 and median change > 0), HURTS (adjusted p < 0.05 and median change < 0),
no effect otherwise.
FL = FedProx; --mu 0.01 (default: the SC2 1-hour optimum, at every horizon) or --mu sc2 (0.01 at 1 h / 6 h,
0.1 at 24 h). m = 0 runs: sc3_new/sc3_new_m0_h*/ (shared by SC3 and SC4).

    cd <project> && python3 -u sc3_sc4_new_compare/stats_collaboration.py --metric mae --mu 0.01 \
        2>&1 | tee sc3_sc4_new_compare/stats_collaboration_mae_mu0.01.log
-> sc3_sc4_new_compare/stats_collaboration_{metric}_mu{mu}.{csv,png}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--metric", default="mae", choices=("mae", "mse"))
_p.add_argument("--mu", default="0.01", choices=("0.01", "sc2"))
_p.add_argument("--scenarios", default="SC3,SC4", help="e.g. SC3 only while SC4 files are still in iCloud")
a = _p.parse_args()
SCS = a.scenarios.split(",")
COL, MET = f"test_{a.metric}", a.metric.upper()
HS, SEEDS, MS = (1, 6, 24), (7, 42, 123, 2024), range(6)
MU = {h: "0.01" for h in HS} if a.mu == "0.01" else {1: "0.01", 6: "0.01", 24: "0.1"}
CL = {"bma": "BMA", "openaq": "OpenAQ"}


def run_dir(sc, h, m):
    if m == 0:
        return P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    return (P / f"sc3_new/sc3_new_runs_h{h}/runs/sc3_m{m}/h{h}") if sc == "SC3" else (P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h{h}")


_cache = {}
def err(sc, h, m, org, meth):
    """-> Series indexed by (group, seed), 24 values"""
    key = (sc if m else "m0", h, m, org, meth)
    if key in _cache:
        return _cache[key]
    R, out = run_dir(sc, h, m), {}
    for s in SEEDS:
        if meth == "Local":
            t = pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").set_index("district")[COL]
        else:
            t = pd.read_csv(R / f"fl_s{s}_mu{MU[h]}" / "per_location_fedavg_summary.csv")
            t = t[t.org == org].set_index("location")[COL]
        assert len(t) == 6, key
        out.update({(g, s): float(v) for g, v in t.items()})
    _cache[key] = pd.Series(out).sort_index()
    assert len(_cache[key]) == 24, key
    return _cache[key]


def test(base, new):
    pct = 100 * (base - new) / base
    return float(np.median(pct)), int((new < base).sum()), float(stats.wilcoxon(base, new).pvalue)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); n = len(p); adj = np.empty(n); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (n - r) * p[i]); adj[i] = min(run, 1.0)
    return adj


rows = []
for sc in SCS:
    for org in ("bma", "openaq"):
        for h in HS:
            for meth in ("Local", "FL"):
                b = err(sc, h, 0, org, meth)
                for m in range(1, 6):
                    med, nb, p = test(b, err(sc, h, m, org, meth))
                    rows.append(dict(family="N neighbour groups", scenario=sc, client=CL[org], horizon_h=h, method=meth,
                                     comparison=f"m={m} vs m=0", m=m, median_pct=med, pairs_better=nb, p=p))
            for m in MS:
                if sc == "SC4" and m == 0:
                    continue                                   # m = 0 is the same run in SC3 and SC4: test once
                med, nb, p = test(err(sc, h, m, org, "Local"), err(sc, h, m, org, "FL"))
                rows.append(dict(family="O other organisation", scenario=sc if m else "SC3=SC4", client=CL[org], horizon_h=h,
                                 method="FL vs Local", comparison=f"FL vs Local at m={m}", m=m, median_pct=med,
                                 pairs_better=nb, p=p))
T = pd.DataFrame(rows)
T["p_holm"] = np.nan
for fam, idx in T.groupby("family").groups.items():
    T.loc[idx, "p_holm"] = holm(T.loc[idx, "p"].values)
T["verdict"] = np.where(T.p_holm < 0.05, np.where(T.median_pct > 0, "HELPS", "HURTS"), "no effect")
OUT = P / "sc3_sc4_new_compare" / (f"stats_collaboration_{a.metric}_mu{a.mu}" + ("" if len(SCS) == 2 else "_" + "-".join(SCS)))
T.round(5).to_csv(f"{OUT}.csv", index=False)

fl = f"FedProx mu={a.mu} at every horizon" if a.mu == "0.01" else "FedProx mu=0.01 (1 h, 6 h) / 0.1 (24 h)"
print(f"{MET}; FL = {fl}; 24 pairs (6 groups x 4 seeds); Wilcoxon, Holm-adjusted within each family "
      f"({(T.family.str[0] == 'N').sum()} neighbour tests, {(T.family.str[0] == 'O').sum()} organisation tests)\n")
for fam, d in T.groupby("family"):
    print(f"==================== {fam}")
    for (sc, cl, h, meth), g in d.groupby(["scenario", "client", "horizon_h", "method"], sort=False):
        print(f"{sc:7s} {cl:6s} {h:2d} h {meth:11s} | " + "  ".join(
            f"m{r.m}: {r.median_pct:+5.1f}% {r.pairs_better:2d}/24 {'+' if r.verdict == 'HELPS' else '-' if r.verdict == 'HURTS' else '.'}"
            for r in g.itertuples()))
print("\nVerdict counts:")
print(T.groupby(["family", "client", "horizon_h"]).verdict.value_counts().unstack(fill_value=0).to_string())

# ---- figure: one heatmap per family; cell = median % change, ring = significant (Holm p < 0.05)
cmap = LinearSegmentedColormap.from_list("rg", ["#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"])
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
fig, axes = plt.subplots(1, 2, figsize=(21, 9.5), facecolor="white", gridspec_kw=dict(width_ratios=(5 * len(SCS), 1 + 5 * len(SCS))))
lim = 30
for ax, fam in zip(axes, ("N neighbour groups", "O other organisation")):
    d = T[T.family == fam]
    if fam.startswith("N"):
        rl = [(cl, h, meth) for cl in ("BMA", "OpenAQ") for h in HS for meth in ("Local", "FL")]
        cols = [(sc, m) for sc in SCS for m in range(1, 6)]
        key = lambda r: ((r.client, r.horizon_h, r.method), (r.scenario, r.m))
        clab = [f"{sc}\nm={m}" for sc, m in cols]
        rlab = [f"{cl} {h} h, {meth}" for cl, h, meth in rl]
        ttl = "Neighbour groups: m = k vs m = 0 (same method)"
    else:
        rl = [(cl, h) for cl in ("BMA", "OpenAQ") for h in HS]
        cols = [("SC3=SC4", 0)] + [(sc, m) for sc in SCS for m in range(1, 6)]
        key = lambda r: ((r.client, r.horizon_h), (r.scenario, r.m))
        clab = ["m=0"] + [f"{sc}\nm={m}" for sc, m in cols[1:]]
        rlab = [f"{cl} {h} h" for cl, h in rl]
        ttl = "Other organisation: FL vs Local (same m)"
    M = np.full((len(rl), len(cols)), np.nan); S = np.zeros_like(M, dtype=bool); N = np.zeros_like(M)
    for r in d.itertuples():
        rk, ck = key(r); i, j = rl.index(rk), cols.index(ck)
        M[i, j], S[i, j], N[i, j] = r.median_pct, r.verdict != "no effect", r.pairs_better
    ax.imshow(np.clip(M, -lim, lim), cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(rl)):
        for j in range(len(cols)):
            ax.text(j, i - 0.12, f"{M[i, j]:+.1f}%", ha="center", va="center", fontsize=11.5,
                    fontweight="bold" if S[i, j] else "normal")
            ax.text(j, i + 0.27, f"{int(N[i, j])}/24", ha="center", va="center", fontsize=9, color="#444444")
            if S[i, j]:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=2.2))
    ax.set_xticks(range(len(cols)), clab, fontsize=12); ax.set_yticks(range(len(rl)), rlab, fontsize=12.5)
    ax.set_title(ttl, fontsize=16, fontweight="bold")
    for y in np.arange(0.5, len(rl) - 1, 1):
        ax.axhline(y, color="white", lw=0.6)
    if fam.startswith("N"):
        if len(SCS) == 2:
            ax.axvline(4.5, color="black", lw=1.5)
        for y in (5.5,):
            ax.axhline(y, color="black", lw=1.5)
    else:
        ax.axvline(0.5, color="black", lw=1.5); ax.axhline(2.5, color="black", lw=1.5)
        if len(SCS) == 2:
            ax.axvline(5.5, color="black", lw=1.5)
fig.suptitle(f"Does collaboration lower the test {MET}? Median % change over 24 pairs (6 district groups x 4 seeds); "
             f"blue = lower error, red = higher; boxed + bold = significant (Wilcoxon, Holm-adjusted p < 0.05)",
             fontsize=16, fontweight="bold", y=0.99)
fig.text(0.5, 0.01, f"FL = {fl.replace('mu', 'μ')}. Small grey number = pairs (of 24) where the collaborative setting has the lower "
         "error. m = number of other district groups whose average PM2.5 is added (SC3: by correlation, SC4: by distance).",
         ha="center", fontsize=12.5, style="italic")
fig.tight_layout(rect=(0, 0.03, 1, 0.95), w_pad=3)
fig.savefig(f"{OUT}.png", dpi=200, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.csv/.png")
