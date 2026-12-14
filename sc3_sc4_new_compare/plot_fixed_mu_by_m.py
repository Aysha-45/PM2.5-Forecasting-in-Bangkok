"""SC3 and SC4 with ONE FL setting for every horizon and every m: FedProx mu = 0.01, the SC2 1-hour optimum
(lowest SC2 1 h MAE / RMSE / MAPE for both clients; scenario-2/sc2_fixed_test/table_metrics.csv). Test MAE (default) or
MSE against m = 0..5, mean over the 6 district groups ('ALL 6') and 4 seeds. Lines: FL (solid) and Local (dashed), SC3
(blue) and SC4 (orange); m = 0 is one run shared by SC3 and SC4. Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h, y-axis
fitted per panel. Star = lowest FL error in that panel. No training (gain_vs_local_m0{_mae}.csv = results CSVs).

    cd <project> && python3 -u sc3_sc4_new_compare/plot_fixed_mu_by_m.py --metric mae 2>&1 | tee sc3_sc4_new_compare/fixed_mu0.01_by_m_mae.log
-> sc3_sc4_new_compare/fixed_mu{mu}_by_m_{metric}.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--metric", default="mae", choices=("mae", "mse"))
_p.add_argument("--mu", default="0.01", choices=("0.01", "0.1", "1.0"))
a = _p.parse_args()
FL, MET = f"FedProx {a.mu}", a.metric.upper()
UNIT = r"$\mu$g/m$^3$" if a.metric == "mae" else r"($\mu$g/m$^3$)$^2$"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / "sc3_sc4_new_compare" / ("gain_vs_local_m0_mae.csv" if a.metric == "mae" else "gain_vs_local_m0.csv"))
STY = {"SC3": "#2a78d6", "SC4": "#e8822d"}
x, rows = np.arange(6), []
fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="white")
for j, h in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax, vals = axes[i, j], []
        for sc in ("SC3", "SC4"):
            d = D[(D.scenario == sc) & (D.client == org) & (D.horizon_h == h)].pivot_table(index="m", columns="method",
                                                                                         values=a.metric).reindex(x)
            for meth, ls, mk in ((FL, "-", "o"), ("Local", "--", "s")):
                v = d[meth].values; vals += list(v)
                ax.plot(x, v, color=STY[sc], ls=ls, marker=mk, ms=8, lw=2.6 if ls == "-" else 2.0, alpha=1 if ls == "-" else 0.8,
                        zorder=3)
                rows += [{"scenario": sc, "client": org, "horizon_h": h, "method": meth, "m": int(m), a.metric: round(float(vv), 4)}
                         for m, vv in zip(x, v)]
            print(f"{title:6s} {h:2d} h {sc}: FL {' '.join(f'{v:.3f}' for v in d[FL].values)} | Local "
                  f"{' '.join(f'{v:.3f}' for v in d['Local'].values)}")
        f3 = D[(D.scenario == "SC3") & (D.client == org) & (D.horizon_h == h) & (D.method == FL)].set_index("m")[a.metric]
        f4 = D[(D.scenario == "SC4") & (D.client == org) & (D.horizon_h == h) & (D.method == FL)].set_index("m")[a.metric]
        both = pd.concat([f3.rename("SC3"), f4.rename("SC4")], axis=1)
        sc_b, m_b = np.unravel_index(np.nanargmin(both.T.values), both.T.shape)
        sc_b = both.columns[sc_b]; m_b = int(both.index[m_b])
        ax.plot(m_b, both.loc[m_b, sc_b], marker="*", ms=24, color=STY[sc_b], markeredgecolor="black", markeredgewidth=1, zorder=5)
        ax.annotate(f"lowest FL: {sc_b} m = {m_b}\n{MET} {both.loc[m_b, sc_b]:.3f}", xy=(0.98, 0.97), xycoords="axes fraction",
                    ha="right", va="top", fontsize=12, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbbbbb"))
        print(f"        lowest FL {MET}: {sc_b} m = {m_b} ({both.loc[m_b, sc_b]:.3f}); FL m = 0: {both.loc[0, 'SC3']:.3f}")
        lo, hi = min(vals), max(vals); pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 2.6 * pad)
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.3, 5.3)
        ax.tick_params(axis="y", labelsize=12.5); ax.grid(alpha=0.25)
        ax.set_title(f"{title}, {h}-hour horizon", fontsize=17, fontweight="bold")
        if j == 0:
            ax.set_ylabel(f"Test {MET} {UNIT}", fontsize=15)
fig.legend(handles=[Line2D([], [], color=STY["SC3"], marker="o", ms=8, lw=2.6, label=f"SC3 FL (FedProx $\\mu$={a.mu})"),
                    Line2D([], [], color=STY["SC4"], marker="o", ms=8, lw=2.6, label=f"SC4 FL (FedProx $\\mu$={a.mu})"),
                    Line2D([], [], color=STY["SC3"], ls="--", marker="s", ms=8, lw=2.0, label="SC3 Local"),
                    Line2D([], [], color=STY["SC4"], ls="--", marker="s", ms=8, lw=2.0, label="SC4 Local")],
           loc="upper center", ncol=4, fontsize=15, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle(f"SC3 and SC4 with one FL setting for all horizons and m (FedProx $\\mu$={a.mu}, the SC2 1-hour optimum): "
             f"test {MET}, mean over the 6 district groups and 4 seeds", fontsize=17, fontweight="bold", y=0.995)
fig.text(0.5, 0.006, "m = number of other district groups whose average PM$_{2.5}$ is added; m = 0 is the same run for SC3 "
         "and SC4. y-axis fitted per panel.", ha="center", fontsize=13, style="italic")
fig.tight_layout(rect=(0, 0.025, 1, 0.925), h_pad=2.0)
OUT = P / "sc3_sc4_new_compare" / f"fixed_mu{a.mu}_by_m_{a.metric}"
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print("saved ->", f"{OUT}.png/.csv")
