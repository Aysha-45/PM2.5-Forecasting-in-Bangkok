"""Paper Fig. 4 on the fixed test data: test MSE, Local vs FedAvg/FedProx (mu = 0, 0.01, 0.1, 1.0), one panel per
client, mean over 4 seeds. No training: the saved models scored on the fixed test windows.
  --scenario sc1 : city-wide, h32 b32 lr 0.001 dropout 0.1        (sc1_fixed_test/eval_per_seed.csv, sc1_eval_fixed_test.py)
  --scenario sc2 : mean over 50 zones; Local BMA h8 b32 lr 0.001 dr 0.3, Local OpenAQ and FL h16 b32 lr 0.01 dr 0.3
                   (scenario-2/sc2_fixed_test/eval_per_zone_seed.csv, scenario-2/sc2_eval_fixed_test.py)

    python3 -u plot_sc1_fig4_fixed.py 2>&1 | tee plots_paper/sc1_fig4_local_vs_mu_mse_fixed.log
    python3 -u plot_sc1_fig4_fixed.py --scenario sc2 2>&1 | tee plots_paper/sc2_local_vs_mu_mse_fixed.log
    python3 -u plot_sc1_fig4_fixed.py --central_persistence 2>&1 | tee plots_paper/sc1_fig4_local_vs_mu_mse_fixed_central_persist.log
    python3 -u plot_sc1_fig4_fixed.py --central_persistence --metric rmse 2>&1 | tee plots_paper/sc1_fig4_local_vs_mu_rmse_fixed_central_persist.log
    (--metric mae / mape the same way)
    python3 -u plot_sc1_fig4_fixed.py --scenario sc2 --central_persistence 2>&1 | tee plots_paper/sc2_local_vs_mu_mse_fixed_central_persist.log
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREY, BLUE, RED = "#808285", "#1F618D", "#C0392B"
MUS = [("0", "FedAvg mu=0"), ("0.01", "FedProx mu=0.01"), ("0.1", "FedProx mu=0.1"), ("1.0", "FedProx mu=1.0")]
p = argparse.ArgumentParser()
p.add_argument("--scenario", choices=("sc1", "sc2"), default="sc1")
p.add_argument("--metric", choices=("mse", "rmse", "mae", "mape"), default="mse",
               help="sc1: rmse / mae / mape = mean of the per-seed values (sc1_fixed_test/table_metrics_per_seed.csv, "
                    "sc1_table_fixed_test.py)")
p.add_argument("--central", action="store_true",
               help="sc2 only: add the Centralized bar but no Persistence bar -> ..._fixed_central.png")
p.add_argument("--central_persistence", action="store_true",
               help="add a Centralized bar and a Persistence bar after the mu groups. "
                    "sc1: Centralized from eval_per_seed.csv, persistence on the fixed test data "
                    "(sc1_fixed_test/persistence_sc1_fixed.csv: BMA 8.27 / OpenAQ 0.65); "
                    "sc2: Centralized from the sc2_fixed_test/cg_* retrain, persistence old value BMA 48.96 / OpenAQ 13.12. "
                    "Output name gets _central_persist")
a = p.parse_args()
EXTRA = {}   # label -> {org: MSE}: single bars after the mu groups
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
if a.scenario == "sc1":
    if a.metric == "mse":
        R = pd.read_csv("sc1_fixed_test/eval_per_seed.csv").groupby(["org", "method"]).new_mse.mean()
        YLAB, YLIM = r"City-wide test MSE ($\mu$g/m$^3$)$^2$", {"bma": 11, "openaq": 11}
    else:   # mean of the per-seed values, as in Table II (sc1_table_fixed_test.py); y top ~ 1.14 x the tallest bar
        T = pd.read_csv("sc1_fixed_test/table_metrics_per_seed.csv", dtype={"mu": str})
        T["method"] = [{"local": "Local", "centralized": "Centralized"}.get(m, f"{m} mu={mu}") for m, mu in zip(T.method, T.mu)]
        R = T.groupby(["org", "method"])[a.metric].mean()
        YLAB, top = {"rmse": (r"City-wide test RMSE ($\mu$g/m$^3$)", 3.5), "mae": (r"City-wide test MAE ($\mu$g/m$^3$)", 2.4),
                     "mape": ("City-wide test MAPE (%)", 7.2)}[a.metric]
        YLIM = {"bma": top, "openaq": top}
    out = Path(f"plots_paper/sc1_fig4_local_vs_mu_{a.metric}_fixed.png")
    if a.central_persistence:   # Centralized: fixed test windows (= the retrain, per seed); persistence: fixed test data
        P = pd.read_csv("sc1_fixed_test/persistence_sc1_fixed.csv").set_index("org")[a.metric]
        EXTRA = {"Centralized": {o: R[(o, "Centralized")] for o in ("bma", "openaq")},
                 "Persistence": {o: P[o] for o in ("bma", "openaq")}}
        out = Path(f"plots_paper/sc1_fig4_local_vs_mu_{a.metric}_fixed_central_persist.png")
else:   # mean over zones per seed, then over seeds (= mean over all zone x seed values)
    if a.metric == "mse":
        E = pd.read_csv("scenario-2/sc2_fixed_test/eval_per_zone_seed.csv")
        R = E.groupby(["org", "method", "seed"]).new_mse.mean().groupby(["org", "method"]).mean()
        YLAB, YLIM = r"Mean zone test MSE ($\mu$g/m$^3$)$^2$", {"bma": 70, "openaq": 20}   # BMA 70: labels clear the legend
    else:   # per-zone metrics of Table II (scenario-2/sc2_table_fixed_test.py); y tops keep the labels off the legend
        T = pd.read_csv("scenario-2/sc2_fixed_test/table_metrics_per_zone_seed.csv", dtype={"mu": str})
        T["method"] = [{"local": "Local", "centralized": "Centralized"}.get(m, f"{m} mu={mu}") for m, mu in zip(T.method, T.mu)]
        R = T.groupby(["org", "method", "seed"])[a.metric].mean().groupby(["org", "method"]).mean()
        YLAB, YLIM = {"rmse": (r"Mean zone test RMSE ($\mu$g/m$^3$)", {"bma": 10, "openaq": 4}),
                      "mae": (r"Mean zone test MAE ($\mu$g/m$^3$)", {"bma": 7, "openaq": 2.5}),
                      "mape": ("Mean zone test MAPE (%)", {"bma": 23, "openaq": 9})}[a.metric]
    out = Path(f"plots_paper/sc2_local_vs_mu_{a.metric}_fixed.png")
    if a.central_persistence or a.central:   # Centralized: retrain on the fixed windows (wide design), mean over zones, then seeds
        C = {}
        for org, cfg in (("bma", "cg_h8_b32_lr0.001_dr0.3"), ("openaq", "cg_h16_b32_lr0.001_dr0.3")):
            fs = sorted(glob.glob(f"scenario-2/sc2_fixed_test/{cfg}/*_{org}/{org}_local_per_district_mae.csv"))
            v = [pd.read_csv(f)[f"test_{a.metric}"] for f in fs]
            assert len(v) == 4 and all(len(z) == 50 for z in v), (org, fs)
            C[org] = float(np.mean([z.mean() for z in v]))
        EXTRA = {"Centralized": C}
        out = Path(f"plots_paper/sc2_local_vs_mu_{a.metric}_fixed_central.png")
    if a.central_persistence:   # persistence: the old-test-data value (OpenAQ MSE 13.12), mean over zones, as chosen;
        # from scenario-2/persistence_sc2.log -- sc2_persistence_per_zone.csv has since been rewritten (OpenAQ 16.73)
        P = {"mse": (48.957, 13.116), "mae": (4.892, 1.516), "rmse": (6.880, 2.536), "mape": (16.288, 5.080)}[a.metric]
        EXTRA["Persistence"] = dict(zip(("bma", "openaq"), P))
        out = Path(f"plots_paper/sc2_local_vs_mu_{a.metric}_fixed_central_persist.png")
EXTRA_STYLE = {"Centralized": dict(color="#2B2B2B", edgecolor="white", linewidth=0.8),
               "Persistence": dict(color="white", edgecolor="#2B2B2B", linewidth=0.8, hatch="////")}
plt.rcParams["hatch.linewidth"] = 0.6


def label(bars):
    for r in bars:
        ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#333")


fig, axes = plt.subplots(1, 2, figsize=(10.0 + 1.6 * bool(EXTRA), 3.6), facecolor="white")
x, w = np.arange(len(MUS)), 0.36
xe = len(MUS) + np.arange(len(EXTRA)) * 0.9 - 0.05   # single bars, set a little closer together
for ax, (org, col, title) in zip(axes, [("bma", BLUE, "BMA"), ("openaq", RED, "OpenAQ")]):
    loc = [R[(org, "Local")]] * len(MUS)
    fl = [R[(org, m)] for _, m in MUS]
    print(f"{title:6s} Local {loc[0]:.3f} | " + " | ".join(f"mu={mu} {v:.3f}" for (mu, _), v in zip(MUS, fl))
          + "".join(f" | {k} {v[org]:.3f}" for k, v in EXTRA.items()))
    label(ax.bar(x - w / 2, loc, w, color=GREY, label="Local", edgecolor="white", linewidth=0.8))
    label(ax.bar(x + w / 2, fl, w, color=col, label="FedAvg/FedProx", edgecolor="white", linewidth=0.8))
    for xi, (k, v) in zip(xe, EXTRA.items()):
        label(ax.bar([xi], [v[org]], w, label=k, **EXTRA_STYLE[k]))
    ax.set_xticks(list(x) + list(xe), [rf"$\mu$={mu}" for mu, _ in MUS] + list(EXTRA), fontsize=9.5)
    ax.set_ylabel(YLAB, fontsize=9.5)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, YLIM[org]); ax.tick_params(axis="y", labelsize=9)
    ax.legend(fontsize=8.5, framealpha=0.95, loc="upper left", ncol=2 if EXTRA else 1)
    for sp in ax.spines.values():
        sp.set_color("#333"); sp.set_linewidth(0.7)
fig.tight_layout()
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
print("saved ->", out, "+ .pdf")
