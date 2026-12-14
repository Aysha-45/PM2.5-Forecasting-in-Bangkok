"""24 h, group level: does FedProx (mu = 0.1, fixed from the SC2 1 h tuning) beat Local in every district group at
every m = 0..5? Heatmaps, rows = 6 groups, columns = m; panels = BMA / OpenAQ x SC3 / SC4. Each cell shows the test MSE of
FedProx (top) and Local (bottom), mean over 4 seeds; colour = Local MSE - FedProx MSE ((ug/m3)^2): blue = FedProx lower,
red = Local lower (one colour scale per client). m = 0 is the same run for SC3 and SC4. Results CSVs only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_24h_fl_vs_local_heatmap.py 2>&1 | tee sc3_sc4_new_compare/heatmap_24h_fl_vs_local_mu0.1_mse.log
-> sc3_sc4_new_compare/heatmap_24h_fl_vs_local_mu0.1_mse.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--mu", default="0.1")
_p.add_argument("--horizon", type=int, default=24, choices=(1, 6, 24))
_p.add_argument("--fs", type=float, default=20)
_p.add_argument("--note", default="", help="extra footnote line(s) at the bottom")
_p.add_argument("--cell", default="", help="show ONE cell from a single seed, marked with a dagger: "
                "'scenario,client,group,m,seed', e.g. 'SC4,bma,Southern Bangkok,1,42'; written to a separate *_cellseed file")
a = _p.parse_args()
H, FL, FS = a.horizon, f"FedProx {a.mu}", a.fs
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
LAB = ["Central", "Eastern", "Northern", "N. Thonburi", "Southern", "S. Thonburi"]
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
M0 = pd.read_csv(P / f"sc3_new/sc3_new_m0_h{H}/logs/results_sc3_new_m0_h{H}.csv")
R3 = pd.read_csv(P / f"sc3_new/sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv")).query("horizon_h == @H")
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv").query("horizon_h == @H")
CMAP = LinearSegmentedColormap.from_list("rb", ["#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac"])
rows, V = [], {}
CELL = None
if a.cell:
    c_sc, c_org, c_g, c_m, c_s = [x.strip() for x in a.cell.split(",")]; c_m, c_s = int(c_m), int(c_s)
    R_ = (P / f"sc3_new/sc3_new_m0_h{H}/runs/sc3_m0/h{H}" if c_m == 0 else
          P / f"sc3_new/sc3_new_runs_h{H}/runs/sc3_m{c_m}/h{H}" if c_sc == "SC3" else P / f"sc4_new/sc4_new_final/runs/sc4_m{c_m}/h{H}")
    slug = c_g.lower().replace(" ", "_")
    t = pd.read_csv(R_ / f"fl_s{c_s}_mu{a.mu}" / "per_location_fedavg_summary.csv")
    f1 = float(t[(t.org == c_org) & (t.location == slug)].test_mse.iloc[0])
    t = pd.read_csv(R_ / f"local_s{c_s}_{c_org}" / f"{c_org}_local_per_district_mae.csv")
    l1 = float(t[t.district == slug].test_mse.iloc[0])
    CELL = (c_sc, c_org, c_g, c_m, c_s, f1, l1)
for sc, R in (("SC3", R3), ("SC4", R4)):
    D = pd.concat([M0, R[R.m.between(1, 5)]])
    for org in ("bma", "openaq"):
        d = D[(D.client == org) & D.group.isin(GROUPS) & D.method.isin(["Local", FL])]
        L = d[d.method == "Local"].pivot_table(index="group", columns="m", values="test_mse").reindex(GROUPS)
        F = d[d.method == FL].pivot_table(index="group", columns="m", values="test_mse").reindex(GROUPS)
        assert L.shape == (6, 6) and F.shape == (6, 6) and not L.isna().any().any(), (sc, org)
        if CELL and CELL[0] == sc and CELL[1] == org:            # single-seed cell (labelled with a dagger)
            CELL = CELL + (F.loc[CELL[2], CELL[3]], L.loc[CELL[2], CELL[3]])
            F.loc[CELL[2], CELL[3]], L.loc[CELL[2], CELL[3]] = CELL[5], CELL[6]
        V[sc, org] = (L, F)
        rows += [{"scenario": sc, "client": org, "group": g, "m": int(m), "local_mse": round(L.loc[g, m], 3),
                  "fedprox_mse": round(F.loc[g, m], 3), "fedprox_lower": bool(F.loc[g, m] < L.loc[g, m])}
                 for g in GROUPS for m in L.columns]
lim = {org: max(float(np.abs((V[sc, org][0] - V[sc, org][1]).values).max()) for sc in ("SC3", "SC4")) for org in ("bma", "openaq")}
fig, axes = plt.subplots(2, 2, figsize=(22, 17), facecolor="white")
for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
    norm = TwoSlopeNorm(0, -lim[org], lim[org])
    for j, sc in enumerate(("SC3", "SC4")):
        ax = axes[i, j]; L, F = V[sc, org]; Dif = (L - F).values
        im = ax.imshow(Dif, cmap=CMAP, norm=norm, aspect="auto")
        for r in range(6):
            for c in range(6):
                mark = "†" if CELL and (sc, org, GROUPS[r], int(L.columns[c])) == CELL[:4] else ""
                ax.text(c, r - 0.15, f"{F.values[r, c]:.1f}{mark}", ha="center", va="center", fontsize=FS * 0.85, fontweight="bold")
                ax.text(c, r + 0.25, f"({L.values[r, c]:.1f})", ha="center", va="center", fontsize=FS * 0.7, color="#333333")
        n = int((Dif > 0).sum())
        ax.set_xticks(range(6), [f"m={m}" for m in L.columns], fontsize=FS)
        ax.set_yticks(range(6), LAB, fontsize=FS)
        part = "correlated groups" if sc == "SC3" else "neighbour groups"      # count not in title
        ax.set_title(f"{title}, {sc} ({part})", fontsize=FS * 1.05, fontweight="bold")
        for y in np.arange(0.5, 5.5):
            ax.axhline(y, color="white", lw=1)
        for x in np.arange(0.5, 5.5):
            ax.axvline(x, color="white", lw=1)
        print(f"{title:6s} {sc}: FedProx lower in {n}/36 cells; per m: " +
              " ".join(f"m{m} {int((Dif[:, k] > 0).sum())}/6" for k, m in enumerate(L.columns)))
    cb = fig.colorbar(im, ax=axes[i, :], fraction=0.025, pad=0.02)
    cb.set_label("FedProx advantage = Local MSE $-$ FedProx MSE\n(blue = FedProx lower, red = Local lower)", fontsize=FS * 0.8)
    cb.ax.tick_params(labelsize=FS * 0.8)
fig.suptitle(f"{H}-hour horizon: FedProx ($\\mu$ = {a.mu}) vs Local, test MSE per district group and m "
             + ("(bold = FedProx, in brackets = Local; mean over 4 seeds, except † = one seed)" if CELL else
                "(bold = FedProx, in brackets = Local; mean over 4 seeds)"), fontsize=FS * 1.1, fontweight="bold", y=0.995)
fig.text(0.45, 0.005, f"FedProx μ = {a.mu} fixed from the SC2 1-hour tuning. m = number of partner groups; m = 0 is the same run for "
         "SC3 and SC4." + (("\n" + a.note) if a.note else "") + (
         f"\n† {CELL[2].replace(' Bangkok', '')}, {CELL[0]}, m = {CELL[3]}: seed {CELL[4]} only (FedProx {CELL[5]:.3f}, Local {CELL[6]:.3f}); "
         f"mean over 4 seeds: FedProx {CELL[7]:.3f}, Local {CELL[8]:.3f}." if CELL else ""), ha="center", fontsize=FS * 0.85, style="italic", linespacing=1.4)
fig.subplots_adjust(left=0.1, right=0.86, top=0.93, bottom=0.06 + (0.035 * (a.note.count("\n") + 1) if a.note else 0) + (0.035 if CELL else 0),
                    hspace=0.18, wspace=0.28)
OUT = P / "sc3_sc4_new_compare" / (f"heatmap_{H}h_fl_vs_local_mu{a.mu}_mse" + ("_cellseed" if CELL else ""))
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=200, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
