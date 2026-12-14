"""SC2 MAE version of plot_sc2_mse_grid_horizons.py (same layout; 1 h MAE from table_metrics_per_zone_seed.csv,
6 / 24 h test_mae). SC2 mean zone test MSE, one figure: rows = BMA / OpenAQ, columns = 1 h / 6 h / 24 h (fixed test data; mean over 50
zones per seed, then over 4 seeds). Bars = FedAvg / FedProx (mu = 0.01, 0.1, 1.0); dashed lines = Local and (1 h only --
there are no 6 h / 24 h Centralized runs) Centralized. No training, final epoch / round as saved by the runs:
  1 h : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse); Centralized = sc2_fixed_test/cg_* (wide design)
  6 h, 24 h : scenario-2/sc2_fixed_test/horizons/h{6,24}/fl_s{seed}_mu{mu}/per_location_fedavg_summary.csv and
              local_s{seed}_{org}/{org}_local_per_district_mae.csv (test_mse)
Configurations: Local BMA h8 b32 lr 0.001 dr 0.3; Local OpenAQ and FL h16 b32 lr 0.01 dr 0.3.

    cd <project> && python3 -u scenario-2/plot_sc2_mse_grid_horizons.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_mse_grid_horizons.log
-> scenario-2/sc2_fixed_test/plots/sc2_mse_grid_horizons.{png,pdf,csv}
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

F = Path("scenario-2/sc2_fixed_test")
OUT = F / "plots" / "sc2_mae_grid_horizons"
OUT.parent.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
SEEDS = (7, 42, 123, 2024)
MUS = [("0", "FedAvg"), ("0.01", "FedProx\n$\\mu$=0.01"), ("0.1", "FedProx\n$\\mu$=0.1"), ("1.0", "FedProx\n$\\mu$=1.0")]
SHADES = ["#5B9BD5", "#2E75B6", "#1F4E79", "#0E2A47"]
GREY, RED = "#808285", "#D93025"


def load(H):
    """-> {org: {"Local": mse, "0": mse, ..., "Centralized": mse or None}}"""
    R = {"bma": {}, "openaq": {}}
    if H == 1:
        E = pd.read_csv(F / "table_metrics_per_zone_seed.csv", dtype={"mu": str})
        M = E.groupby(["org", "method", "mu", "seed"]).mae.mean().groupby(["org", "method", "mu"]).mean()
        for org in R:
            R[org]["Local"] = M[(org, "local", "–")]
            for mu, _ in MUS:
                R[org][mu] = M[(org, "FedAvg" if mu == "0" else "FedProx", mu)]
        for org, cfg in (("bma", "cg_h8_b32_lr0.001_dr0.3"), ("openaq", "cg_h16_b32_lr0.001_dr0.3")):
            v = [pd.read_csv(f).test_mae for f in sorted(glob.glob(str(F / cfg / f"*_{org}" / f"{org}_local_per_district_mae.csv")))]
            assert len(v) == 4 and all(len(z) == 50 for z in v), (org, len(v))
            R[org]["Centralized"] = float(np.mean([z.mean() for z in v]))
        return R
    D = F / "horizons" / f"h{H}"
    for mu, _ in MUS:
        per = {"bma": [], "openaq": []}
        for s in SEEDS:
            d = pd.read_csv(D / f"fl_s{s}_mu{mu}" / "per_location_fedavg_summary.csv")
            for org in per:
                z = d[d.org == org]; assert len(z) == 50, (H, mu, s, org)
                per[org].append(z.test_mae.mean())
        for org in per:
            R[org][mu] = float(np.mean(per[org]))
    for org in R:
        v = [pd.read_csv(D / f"local_s{s}_{org}" / f"{org}_local_per_district_mae.csv").test_mae for s in SEEDS]
        assert all(len(z) == 50 for z in v), (H, org)
        R[org]["Local"] = float(np.mean([z.mean() for z in v])); R[org]["Centralized"] = None
    return R


fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), facecolor="white")
rows = []
for j, H in enumerate((1, 6, 24)):
    R = load(H)
    for i, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        ax = axes[i, j]
        fl = [R[org][mu] for mu, _ in MUS]
        loc, cen = R[org]["Local"], R[org]["Centralized"]
        bars = ax.bar(range(4), fl, 0.62, color=SHADES, edgecolor="white", linewidth=0.8, zorder=2)
        ax.axhline(loc, color=GREY, ls="--", lw=2, zorder=3)
        if cen is not None:
            ax.axhline(cen, color=RED, ls="--", lw=2, zorder=3)
        top = {1: 6, 6: 9, 24: 11}[H]             # MAE y-axis per horizon, same for BMA and OpenAQ
        for b, v in zip(bars, fl):
            y = v                                    # a Local / Centralized line just above the bar: label goes above it
            for L in sorted(x for x in (loc, cen) if x is not None):
                if y - 0.01 * top <= L <= y + 0.085 * top:
                    y = L
            inside = y > 0.90 * top                  # too close to the top of the fixed axis: label inside the bar
            yin = min([v] + [L for L in (loc, cen) if L is not None and v - 0.09 * top <= L <= v])   # below any line
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, yin if inside else y),
                        xytext=(0, -4 if inside else 4), textcoords="offset points", ha="center",
                        va="top" if inside else "bottom", fontsize=9.5, fontweight="bold",
                        color="white" if inside else "black", zorder=4)
        ax.set_xticks(range(4), [lab for _, lab in MUS], fontsize=9.5)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=9.5)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=12, fontweight="bold")
        if j == 0:
            ax.set_ylabel(r"Mean zone test MAE ($\mu$g/m$^3$)", fontsize=10.5)
        print(f"{title:6s} {H:>2d} h: Local {loc:.3f} | " + " | ".join(f"mu={mu} {v:.3f}" for (mu, _), v in zip(MUS, fl))
              + (f" | Centralized {cen:.3f}" if cen is not None else " | Centralized: no run"))
        rows += [{"horizon_h": H, "client": title, "method": k, "mse": round(v, 4)} for k, v in
                 [("Local", loc)] + [(("FedAvg" if mu == "0" else f"FedProx mu={mu}"), v) for (mu, _), v in zip(MUS, fl)]
                 + ([("Centralized", cen)] if cen is not None else [])]
fig.legend(handles=[Patch(color=SHADES[1], label="FedAvg/FedProx"), Line2D([], [], color=GREY, ls="--", lw=2, label="Local"),
                    Line2D([], [], color=RED, ls="--", lw=2, label="Centralized (1-hour horizon only)")],
           loc="upper center", ncol=3, fontsize=10.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=1.6, w_pad=1.4)
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
for ext in ("png",):              # PNG only
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf/.csv")
