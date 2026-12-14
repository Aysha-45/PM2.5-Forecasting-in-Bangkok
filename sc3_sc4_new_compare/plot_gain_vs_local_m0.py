"""Relative gain of EVERY method and every m over ONE baseline: Local at m = 0 (no federation, no partner groups). Group level, mean over the 6 district groups ('ALL 6'), mean over 4 seeds, MSE (default) or MAE (--metric mae):
  gain = 100 * (MSE(Local, m = 0) - MSE(method, m)) / MSE(Local, m = 0)      (> 0: better than Local without partners)
At m = 0 the gap between the FL lines and Local = what federation adds; along m = what partner groups add.
m = 0 .. 5 (m = number of OTHER groups; m = 6 dropped). m = 0 = one set of runs shared by SC3 and SC4 (ASUS, like SC3).
One figure per scenario: rows = BMA / OpenAQ, columns = 1 / 6 / 24 h, same y-axis in all panels. Grey band = +-1 seed
SD of Local at m = 0 (as % of its MSE). Results CSVs + per-seed m = 0 Local summaries only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_gain_vs_local_m0.py 2>&1 | tee sc3_sc4_new_compare/gain_vs_local_m0.log
-> sc3_sc4_new_compare/gain_vs_local_m0_{SC3,SC4}.png, gain_vs_local_m0.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--group", default="ALL 6", help="'ALL 6' (mean of the 6 groups, default) or one district group, e.g. "
                "'Central Bangkok'; 'each' = the 6 groups one by one, all with the same y-axis")
_p.add_argument("--scenarios", default="SC3,SC4")
_p.add_argument("--metric", default="mse", choices=("mse", "mae"), help="mae: less sensitive to single failed runs")
a = _p.parse_args()
SCS = a.scenarios.split(",")
COL, MET = f"test_{a.metric}", a.metric.upper()
SFX = "" if a.metric == "mse" else "_mae"            # MSE file names unchanged
HS, SEEDS = (1, 6, 24), (7, 42, 123, 2024)
METH = [("Local", "Local", "#555555", "s", "--"), ("FedAvg", "FedAvg", "#9ecae1", "^", "-"),
        ("FedProx 0.01", r"FedProx $\mu$=0.01", "#4292c6", "o", "-"), ("FedProx 0.1", r"FedProx $\mu$=0.1", "#2171b5", "D", "-"),
        ("FedProx 1.0", r"FedProx $\mu$=1.0", "#08306b", "v", "-")]
TXT = {"FedAvg": "#4a90c8", "Local": "#333333"}       # label text colours (FedAvg's line colour is too light for text)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
GROUPS = ["Central Bangkok", "Eastern Bangkok", "Northern Bangkok", "Northern Thonburi", "Southern Bangkok", "Southern Thonburi"]
RUN_GROUPS = GROUPS if a.group == "each" else [a.group]
SLUG = lambda g: g.lower().replace(" ", "_")


def local_sd_pct(h, org, grp):
    R = P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    v = []
    for s in SEEDS:
        t = pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv")
        v.append(t[COL].mean() if grp == "ALL 6" else float(t[t.district == SLUG(grp)][COL].iloc[0]))
    return 100 * np.std(v, ddof=1) / np.mean(v)


rows, x = [], np.arange(6)
G = {}
for grp in RUN_GROUPS:
  A = lambda R: R[(R.group == grp) & (R.m <= 5)]
  D = {"SC3": pd.concat([A(M0), A(R3)]), "SC4": pd.concat([A(M0), A(R4)])}
  for sc in SCS:
      for h in HS:
          for org in ("bma", "openaq"):
              d = D[sc][(D[sc].horizon_h == h) & (D[sc].client == org)].pivot_table(index="m", columns="method",
                                                                                    values=COL).reindex(x)
              assert d.notna().all().all(), (grp, sc, h, org)
              base = d.loc[0, "Local"]
              G[grp, sc, h, org] = 100 * (base - d) / base
              for meth, *_ in METH:
                  rows += [{"group": grp, "scenario": sc, "horizon_h": h, "client": org, "method": meth, "m": int(m),
                            a.metric: round(float(d.loc[m, meth]), 4),
                            "gain_pct_vs_local_m0": round(float(G[grp, sc, h, org].loc[m, meth]), 2)} for m in x]
lo = min(float(g.values.min()) for g in G.values()); hi = max(float(g.values.max()) for g in G.values())
lim = (max(np.floor(min(lo, -5) / 10) * 10, -60.0), np.ceil(max(hi, 5) / 10) * 10)   # below -60: pinned at the edge
for grp, sc in [(g, c) for g in RUN_GROUPS for c in SCS]:
    fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="white", sharey=True)
    for j, h in enumerate(HS):
        for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
            ax, g = axes[i, j], G[grp, sc, h, org]
            sd = local_sd_pct(h, org, grp)
            ax.axhspan(-sd, sd, color="#d9d9d9", alpha=0.55, zorder=0)
            ax.axhline(0, color="black", lw=1.0, zorder=1)
            pinned = {}
            for meth, lab, col, mk, ls in METH:
                v = g[meth].values
                ax.plot(x, np.maximum(v, lim[0]), color=col, ls=ls, marker=mk, ms=9, lw=2.6, label=lab, zorder=3)
                for m, vv in zip(x, v):
                    if vv < lim[0]:                     # below the axis: drawn at the edge, true value written
                        pinned.setdefault(m, []).append((vv, meth, col))
                        print(f"  note: {grp} {sc} {title} {h} h m{m} {meth} = {vv:.1f} % below the y-axis ({lim[0]:g}), pinned")
            for m, L in pinned.items():                 # several pinned at one m: labels stacked, in the method's colour
                for k, (vv, meth, col) in enumerate(sorted(L)):
                    ax.annotate(f"{vv:.0f} %", (m, lim[0]), xytext=(8, 10 + 17 * k), textcoords="offset points", fontsize=12,
                                fontweight="bold", color=TXT.get(meth, col), annotation_clip=False, zorder=6,
                                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
            print(f"{grp} {sc} {title:6s} {h:2d} h (Local m0 seed SD {sd:4.1f} %): " + " | ".join(
                f"{meth} " + " ".join(f"{v:+.0f}" for v in g[meth].values) for meth, *_ in METH), flush=True)
            ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.3, 5.3); ax.set_ylim(*lim)
            ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
            ax.set_title(f"{title}, {h}-hour horizon", fontsize=18, fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{MET} gain over Local at m = 0 (%)", fontsize=15)
            ax.text(0.02, 0.97, "above 0: better than Local at m = 0", transform=ax.transAxes, va="top", fontsize=12, color="#2d6a2d")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=15, frameon=False,
               bbox_to_anchor=(0.5, 0.955))
    part = "correlation-ranked" if sc == "SC3" else "distance-ranked"
    fig.suptitle(f"{sc} ({part} partner groups): gain in test {MET} over Local at m = 0 (no federation, no partners), "
                 + ("mean over the 6 groups and 4 seeds" if grp == "ALL 6" else f"{grp}, mean over 4 seeds"), fontsize=18, fontweight="bold", y=0.995)
    fig.text(0.5, 0.004, "Above 0: better than Local at m = 0; below 0: worse. At m = 0 the FL$-$Local gap = effect of federation; "
             "along m = effect of adding partner groups.\nGrey band = $\\pm$1 seed SD of Local at m = 0. Points below the axis are "
             "drawn at the edge with their value written. m = 0 is the same run for SC3 and SC4.",
             ha="center", va="bottom", fontsize=13, style="italic", linespacing=1.4)
    fig.tight_layout(rect=(0, 0.045, 1, 0.925), h_pad=2.0)
    fig.savefig(P / "sc3_sc4_new_compare" / (f"gain_vs_local_m0{SFX}_{sc}.png" if grp == "ALL 6" else f"gain_vs_local_m0{SFX}_{sc}_{SLUG(grp)}.png"), dpi=220, facecolor="white")   # PNG only
    plt.close(fig)
CSV = f"gain_vs_local_m0{SFX}.csv" if a.group == "ALL 6" else f"gain_vs_local_m0{SFX}_{'groups' if a.group == 'each' else SLUG(a.group)}_{'-'.join(SCS)}.csv"
pd.DataFrame(rows).to_csv(P / "sc3_sc4_new_compare" / CSV, index=False)
print("saved ->", CSV, "+ PNGs; y-axis", lim)
