"""Paper Figs. 4 and 6, reference-line style: FedAvg/FedProx (mu = 0, 0.01, 0.1, 1.0) as bars per client, with
Local, Centralized and Persistence as horizontal lines. Fixed test data, mean of 4 seeds. Values = Table II.
  --scenario sc1 : city-wide (sc1_fixed_test/eval_per_seed.csv, sc1_eval_fixed_test.py); persistence on the fixed
                   test data (sc1_fixed_test/persistence_sc1_fixed.csv)
  --scenario sc2 : mean over 50 zones per seed, then over seeds (scenario-2/sc2_fixed_test/eval_per_zone_seed.csv);
                   Centralized = the retrain on the fixed windows (scenario-2/sc2_fixed_test/cg_*); persistence
                   = the old-test-data value (scenario-2/persistence_sc2.log)

    python3 -u plot_sc1_fig4_lines.py 2>&1 | tee plots_paper/sc1_fig4_lines_fixed.log
    python3 -u plot_sc1_fig4_lines.py --scenario sc2 2>&1 | tee plots_paper/sc2_fig6_lines_fixed.log
    (--no_persistence: same figure without the Persistence line -> ..._nopersist.png)
"""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

MUS = [("FedAvg mu=0", "FedAvg"), ("FedProx mu=0.01", "FedProx\n$\\mu$ = 0.01"),
       ("FedProx mu=0.1", "FedProx\n$\\mu$ = 0.1"), ("FedProx mu=1.0", "FedProx\n$\\mu$ = 1.0")]   # as Fig. 9
BARS = ["#5B9BD5", "#2E75B6", "#1F4E79", "#0D2B45"]
LINES = {"Persistence": dict(color="#E3B505", ls=":", lw=1.8),      # yellow
         "Local": dict(color="#7F7F7F", ls="--", lw=1.8),           # grey
         "Centralized": dict(color="#C0392B", ls="--", lw=1.8)}     # red
p = argparse.ArgumentParser()
p.add_argument("--scenario", choices=("sc1", "sc2"), default="sc1")
p.add_argument("--no_persistence", action="store_true", help="leave out the Persistence line -> ..._nopersist.png")
a = p.parse_args()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

if a.scenario == "sc1":
    R = pd.read_csv("sc1_fixed_test/eval_per_seed.csv").groupby(["org", "method"]).new_mse.mean()
    P = pd.read_csv("sc1_fixed_test/persistence_sc1_fixed.csv").set_index("org").mse
    C = {o: R[(o, "Centralized")] for o in ("bma", "openaq")}
    YLAB, YLIM, NCOL = r"City-wide test MSE ($\mu$g/m$^3$)$^2$", {"bma": 11, "openaq": 2.5}, 2   # 2-column legend, as SC2
    YMIN = {"bma": 0, "openaq": 0}
    out = Path("plots_paper/sc1_fig4_lines_fixed.png")
else:
    E = pd.read_csv("scenario-2/sc2_fixed_test/eval_per_zone_seed.csv")
    R = E.groupby(["org", "method", "seed"]).new_mse.mean().groupby(["org", "method"]).mean()
    C = {}
    for org, cfg in (("bma", "cg_h8_b32_lr0.001_dr0.3"), ("openaq", "cg_h16_b32_lr0.001_dr0.3")):
        fs = sorted(glob.glob(f"scenario-2/sc2_fixed_test/{cfg}/*_{org}/{org}_local_per_district_mae.csv"))
        v = [pd.read_csv(f).test_mse for f in fs]
        assert len(v) == 4 and all(len(z) == 50 for z in v), (org, fs)
        C[org] = float(np.mean([z.mean() for z in v]))
    P = {"bma": 48.957, "openaq": 13.116}   # old-test-data persistence (persistence_sc2.log)
    YLAB, YLIM, NCOL = r"Mean zone test MSE ($\mu$g/m$^3$)$^2$", {"bma": 70, "openaq": 21}, 2   # 2-column legend clears the bars
    YMIN = {"bma": 0, "openaq": 0}   # start at 0 (set BMA to 44 to separate its three lines; adds a "//" mark)
    out = Path("plots_paper/sc2_fig6_lines_fixed.png")

if a.no_persistence:
    out = out.with_name(out.stem + "_nopersist.png")
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.9), facecolor="white")
x = np.arange(len(MUS))
for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
    fl = [R[(org, m)] for m, _ in MUS]
    ref = {"Persistence": P[org], "Local": R[(org, "Local")], "Centralized": C[org]}
    if a.no_persistence:
        ref.pop("Persistence")
    print(f"{title:6s} " + " | ".join(f"{k} {v:.3f}" for k, v in ref.items()) + " | "
          + " | ".join(f"{m} {v:.3f}" for (m, _), v in zip(MUS, fl)))
    bars = ax.bar(x, fl, 0.62, color=BARS, edgecolor="white", linewidth=0.8, zorder=2)
    for r in bars:
        ax.annotate(f"{r.get_height():.2f}", (r.get_x() + r.get_width() / 2, r.get_height()), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#222",
                    zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))   # labels stay readable over the lines
    for k, v in ref.items():
        ax.axhline(v, zorder=3, label=k, **LINES[k])
    ax.set_xticks(x, [lab for _, lab in MUS], fontsize=9)
    ax.set_ylabel(YLAB, fontsize=9.5)
    ax.set_ylim(YMIN[org], YLIM[org]); ax.tick_params(axis="y", labelsize=9)
    if YMIN[org] > 0:   # "//" on the y-axis: the axis does not start at zero
        kw = dict(transform=ax.transAxes, color="#333", lw=0.9, clip_on=False, zorder=6)
        for y0 in (0.025, 0.045):
            ax.plot((-0.012, 0.012), (y0 - 0.012, y0 + 0.012), **kw)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    h, lab = ax.get_legend_handles_labels()
    h = [plt.Rectangle((0, 0), 1, 1, color=BARS[1])] + h
    ax.legend(h, ["FedAvg/FedProx"] + lab, loc="upper left", ncol=NCOL, frameon=True, framealpha=0.95, fontsize=8.5,
              handlelength=2.4)
    for sp in ax.spines.values():
        sp.set_color("#333"); sp.set_linewidth(0.7)
fig.tight_layout()
fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
print("saved ->", out, "+ .pdf")
