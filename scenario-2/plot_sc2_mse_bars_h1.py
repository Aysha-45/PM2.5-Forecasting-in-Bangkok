"""SC2 1-hour horizon, mean zone test MSE (mean over 50 zones per seed, then over 4 seeds), one panel per client; same
style as scenario-1/plot_sc1_mse_bars_horizons.py (every text size 18). Bars = FedAvg / FedProx (mu = 0.01, 0.1, 1.0);
lines = Local, Centralized, Persistence. No training:
  Local / FL  : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse)
  Centralized : scenario-2/sc2_fixed_test/cg_* (wide design), as plot_sc2_mse_grid_horizons.py
  Persistence : old-test-data value BMA 48.957 / OpenAQ 13.116 (scenario-2/persistence_sc2.log), as plot_sc1_fig4_fixed.py

    cd <project> && python3 -u scenario-2/plot_sc2_mse_bars_h1.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_mse_bars_h1.log
-> scenario-2/sc2_fixed_test/plots/sc2_mse_bars_h1.{png,csv}
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = Path("scenario-2/sc2_fixed_test")
OUT = F / "plots" / "sc2_mse_bars_h1"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
MUS = [("FedAvg mu=0", "FedAvg"), ("FedProx mu=0.01", "FedProx\n$\\mu$ = 0.01"), ("FedProx mu=0.1", "FedProx\n$\\mu$ = 0.1"),
       ("FedProx mu=1.0", "FedProx\n$\\mu$ = 1.0")]
SHADES = ["#429DDA", "#0077BB", "#004F7D", "#002C47"]
GREY, RED, YEL = "#808285", "#D93025", "#ECB300"
FS = 18                                     # every text in the figure
PER = {"bma": 48.957, "openaq": 13.116}
ORDER = ["FedAvg/FedProx", "Persistence", "Local", "Centralized"]   # legend: 2 columns, filled column by column

E = pd.read_csv(F / "eval_per_zone_seed.csv")
assert (E.groupby(["org", "method"]).size() == 200).all()
R = E.groupby(["org", "method", "seed"]).new_mse.mean().groupby(["org", "method"]).mean()
CEN = {}
for org, cfg in (("bma", "cg_h8_b32_lr0.001_dr0.3"), ("openaq", "cg_h16_b32_lr0.001_dr0.3")):
    v = [pd.read_csv(f).test_mse for f in sorted(glob.glob(str(F / cfg / f"*_{org}" / f"{org}_local_per_district_mae.csv")))]
    assert len(v) == 4 and all(len(z) == 50 for z in v), (org, len(v))
    CEN[org] = float(np.mean([z.mean() for z in v]))

rows = []
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), facecolor="white")
for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
    fl = [R[(org, m)] for m, _ in MUS]
    loc, cen, per = R[(org, "Local")], CEN[org], PER[org]
    bars = ax.bar(range(4), fl, 0.6, color=SHADES, edgecolor="white", linewidth=0.8, label="FedAvg/FedProx", zorder=2)
    ax.axhline(loc, color=GREY, ls="--", lw=2, label="Local", zorder=3)
    ax.axhline(cen, color=RED, ls="--", lw=2, label="Centralized", zorder=3)
    ax.axhline(per, color=YEL, ls=":", lw=2.4, label="Persistence", zorder=3)
    top = max(fl + [loc, cen, per]) * 1.5
    for b, v in zip(bars, fl):
        y = v                                    # a line just above the bar: label goes above it
        for L in sorted((loc, cen, per)):
            if y - 0.01 * top <= L <= y + 0.075 * top:
                y = L
        ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, y), xytext=(0, 4),
                    textcoords="offset points", ha="center", va="bottom", fontsize=FS, fontweight="bold", zorder=4)
    ax.set_xticks(range(4), [lab for _, lab in MUS], fontsize=FS)
    ax.set_ylabel(r"Mean zone test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
    ax.set_title(title, fontsize=FS, fontweight="bold")
    ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS)
    hl = dict(zip(*ax.get_legend_handles_labels()[::-1]))
    ax.legend([hl[k] for k in ORDER], ORDER, fontsize=FS, framealpha=0.95, loc="upper left", ncol=2,
              handlelength=1.6, columnspacing=1.0, borderaxespad=0.3)
    print(f"{title:6s} 1 h: Local {loc:.3f} | " + " | ".join(f"{m} {v:.3f}" for (m, _), v in zip(MUS, fl))
          + f" | Centralized {cen:.3f} | Persistence {per:.3f}")
    rows += [{"client": title, "method": k, "mse": round(v, 4)} for k, v in
             [("Local", loc)] + [(m, v) for (m, _), v in zip(MUS, fl)] + [("Centralized", cen), ("Persistence", per)]]
fig.tight_layout()
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", f"{OUT}.png/.csv")
