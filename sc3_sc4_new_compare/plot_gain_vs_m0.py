"""Relative gain over m = 0 (no partner-group input) as m grows: does adding more partner
groups reduce the error? Group level, mean over the 6 district groups ('ALL 6'), mean over 4 seeds, test MSE.
  gain(m) = 100 * (MSE(m = 0) - MSE(m)) / MSE(m = 0)      (> 0: better than no partners)
m = 0 .. 5. m = 0 is one set of runs that serves
both SC3 and SC4 (no partners -> nothing to rank), trained on the ASUS like SC3 (sc3_new/sc3_new_m0_h{1,6,24}/).
Rows = BMA / OpenAQ, columns = 1 / 6 / 24 h, same y-axis in every panel (normalised). Lines: best FL at each m (lowest
MSE of FedAvg / FedProx mu 0.01 / 0.1 / 1.0) and Local, for SC3 and SC4; the
FL baseline is the best FL at m = 0. Grey band = +-1 seed SD at m = 0 (as % of its MSE): gains inside it are within
run-to-run noise. Results CSVs + per-seed m = 0 summaries only, no training.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_gain_vs_m0.py 2>&1 | tee sc3_sc4_new_compare/gain_vs_m0.log
-> sc3_sc4_new_compare/gain_vs_m0.{png,csv}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
HS, SEEDS = (1, 6, 24), (7, 42, 123, 2024)
FL = ["FedAvg", "FedProx 0.01", "FedProx 0.1", "FedProx 1.0"]
MU = {"FedAvg": "0", "FedProx 0.01": "0.01", "FedProx 0.1": "0.1", "FedProx 1.0": "1.0"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

M0 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_m0_h{h}/logs/results_sc3_new_m0_h{h}.csv") for h in HS])
R3 = pd.concat([pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
                .query("horizon_h == @h") for h in HS])
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
A = lambda R: R[(R.group == "ALL 6") & (R.m <= 5)]
D = {"SC3": pd.concat([A(M0), A(R3)]), "SC4": pd.concat([A(M0), A(R4)])}


def seed_sd_pct(h, org, method):
    """SD over the 4 seeds of the 6-group mean MSE at m = 0, as % of the 4-seed mean"""
    R = P / f"sc3_new/sc3_new_m0_h{h}/runs/sc3_m0/h{h}"
    v = []
    for s in SEEDS:
        if method == "Local":
            v.append(pd.read_csv(R / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").test_mse.mean())
        else:
            t = pd.read_csv(R / f"fl_s{s}_mu{MU[method]}" / "per_location_fedavg_summary.csv")
            v.append(t[t.org == org].test_mse.mean())
    return 100 * np.std(v, ddof=1) / np.mean(v), float(np.mean(v))


rows, x = [], np.arange(6)
fig, axes = plt.subplots(2, 3, figsize=(19, 10.5), facecolor="white", sharey=True)
STY = {"SC3": "#2a78d6", "SC4": "#e8822d"}
for j, h in enumerate(HS):
    for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        base = {}
        for sc in ("SC3", "SC4"):
            d = D[sc][(D[sc].horizon_h == h) & (D[sc].client == org)].pivot_table(index="m", columns="method",
                                                                                  values="test_mse").reindex(x)
            assert d.notna().all().all(), (sc, h, org)
            fl_best, fl_name = d[FL].min(axis=1), d[FL].idxmin(axis=1)
            for kind, ser, ls, mk in (("best FL", fl_best, "-", "o"), ("Local", d["Local"], "--", "s")):
                g = 100 * (ser.iloc[0] - ser) / ser.iloc[0]
                ax.plot(x, g.values, color=STY[sc], ls=ls, marker=mk, ms=9, lw=2.6, zorder=3)
                rows += [{"horizon_h": h, "client": title, "scenario": sc, "line": kind, "m": int(m), "mse": round(float(v), 4),
                          "gain_pct_vs_m0": round(float(gg), 2),
                          "fl_method": fl_name[m] if kind == "best FL" else "Local"} for m, v, gg in zip(x, ser, g)]
                print(f"{title:6s} {h:2d} h {sc} {kind:7s}: gain % m0..5 = " + " ".join(f"{v:+6.1f}" for v in g)
                      + (f"   (best FL: {', '.join(fl_name)})" if kind == "best FL" else ""), flush=True)
            base[sc] = fl_name[0]
        sd, _ = seed_sd_pct(h, org, base["SC3"])
        sdl, _ = seed_sd_pct(h, org, "Local")
        band = max(sd, sdl)
        ax.axhspan(-band, band, color="#d9d9d9", alpha=0.55, zorder=0)
        ax.axhline(0, color="black", lw=1.0, zorder=1)
        print(f"        seed SD at m = 0: best FL ({base['SC3']}) {sd:.1f} %, Local {sdl:.1f} % -> band +-{band:.1f} %")
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.3, 5.3)
        ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
        ax.set_title(f"{title}, {h}-hour horizon", fontsize=18, fontweight="bold")
        if j == 0:
            ax.set_ylabel("MSE gain over m = 0 (%)", fontsize=15)
        ax.text(0.02, 0.97, "better than no partners", transform=ax.transAxes, va="top", fontsize=12, color="#2d6a2d")
        ax.text(0.02, 0.03, "worse than no partners", transform=ax.transAxes, va="bottom", fontsize=12, color="#9b2d20")
fig.legend(handles=[Line2D([], [], color=STY["SC3"], marker="o", ms=9, lw=2.6, label="SC3 (correlation), best FL"),
                    Line2D([], [], color=STY["SC4"], marker="o", ms=9, lw=2.6, label="SC4 (distance), best FL"),
                    Line2D([], [], color=STY["SC3"], ls="--", marker="s", ms=8, lw=2.6, label="SC3 Local"),
                    Line2D([], [], color=STY["SC4"], ls="--", marker="s", ms=8, lw=2.6, label="SC4 Local"),
                    Patch(color="#d9d9d9", label="$\\pm$1 seed SD at m = 0 (noise)")],
           loc="upper center", ncol=5, fontsize=14, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Gain in test MSE over m = 0 (no partner groups) as partner groups are added, mean over the 6 district "
             "groups and 4 seeds", fontsize=18, fontweight="bold", y=0.995)
fig.text(0.5, 0.005, "m = number of other groups whose average PM$_{2.5}$ is added; m = 0 is the same run for SC3 and SC4. "
         "Best FL = lowest MSE of FedAvg / FedProx ($\\mu$ = 0.01, 0.1, 1.0) at each m.", ha="center", fontsize=13,
         style="italic")
fig.tight_layout(rect=(0, 0.025, 1, 0.925), h_pad=2.0)
OUT = P / "sc3_sc4_new_compare" / "gain_vs_m0"
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
