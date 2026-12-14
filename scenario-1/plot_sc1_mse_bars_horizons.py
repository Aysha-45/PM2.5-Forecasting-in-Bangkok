"""SC1 city-wide test MSE at 1 h, 6 h and 24 h on the fixed test data, one figure per horizon, one panel per client:
bars = FedAvg / FedProx (mu = 0.01, 0.1, 1.0), dashed lines = Local and (1 h only) Centralized. Mean over 4 seeds.
No training: reads sc1_fixed_test/eval_per_seed.csv (1 h), eval_h6_per_seed.csv, eval_h24_per_seed.csv (column new_mse).
There are no Centralized runs at 6 h / 24 h, so those figures have the Local line only.

    cd <project> && python3 -u scenario-1/plot_sc1_mse_bars_horizons.py 2>&1 | tee scenario-1/plots_paper/sc1_mse_bars_horizons.log
-> scenario-1/plots_paper/sc1_mse_bars_h{1,6,24}.{png,pdf}, sc1_mse_bars_horizons.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("scenario-1/plots_paper")
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
FILES = {1: "eval_per_seed.csv", 6: "eval_h6_per_seed.csv", 24: "eval_h24_per_seed.csv"}
MUS = [("FedAvg mu=0", "FedAvg"), ("FedProx mu=0.01", "FedProx\n$\\mu$ = 0.01"), ("FedProx mu=0.1", "FedProx\n$\\mu$ = 0.1"),
       ("FedProx mu=1.0", "FedProx\n$\\mu$ = 1.0")]
SHADES = ["#429DDA", "#0077BB", "#004F7D", "#002C47"]
GREY, RED, YEL = "#808285", "#D93025", "#ECB300"
FS = 18                                     # every text in the figure
PER = pd.read_csv("sc1_fixed_test/persistence_sc1_fixed.csv").set_index("org").mse   # persistence, fixed test data, 1 h only
ORDER = ["FedAvg/FedProx", "Persistence", "Local", "Centralized"]   # legend: 2 columns, filled column by column
rows = []
for H, f in FILES.items():
    E = pd.read_csv(Path("sc1_fixed_test") / f)
    assert (E.groupby(["org", "method"]).size() == 4).all(), f
    R = E.groupby(["org", "method"]).new_mse.mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), facecolor="white")
    for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
        fl = [R[(org, m)] for m, _ in MUS]
        loc = R[(org, "Local")]
        cen = R[(org, "Centralized")] if (org, "Centralized") in R.index else None
        per = float(PER[org]) if H == 1 else None
        bars = ax.bar(range(4), fl, 0.6, color=SHADES, edgecolor="white", linewidth=0.8, label="FedAvg/FedProx", zorder=2)
        ax.axhline(loc, color=GREY, ls="--", lw=2, label="Local", zorder=3)
        if cen is not None:
            ax.axhline(cen, color=RED, ls="--", lw=2, label="Centralized", zorder=3)
        if per is not None:
            ax.axhline(per, color=YEL, ls=":", lw=2.4, label="Persistence", zorder=3)
        top = max(fl + [loc] + ([per] if per is not None else [])) * 1.3
        for b, v in zip(bars, fl):
            y = v                                    # a Local / Centralized line just above the bar: label goes above it
            for L in sorted(x for x in (loc, cen, per) if x is not None):
                if y - 0.01 * top <= L <= y + 0.075 * top:
                    y = L
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, y), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=FS, fontweight="bold")
        ax.set_xticks(range(4), [lab for _, lab in MUS], fontsize=FS)
        ax.set_ylabel(r"City-wide test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS)
        ax.set_title(title, fontsize=FS, fontweight="bold")
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS)
        hl = dict(zip(*ax.get_legend_handles_labels()[::-1]))
        ax.legend([hl[k] for k in ORDER if k in hl], [k for k in ORDER if k in hl], fontsize=FS, framealpha=0.95,
                  loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.3)
        msg = (f"{H:>2d} h {title:6s} Local {loc:.3f} | " + " | ".join(f"{m} {v:.3f}" for (m, _), v in zip(MUS, fl))
               + (f" | Centralized {cen:.3f}" if cen is not None else " | Centralized: no run")
               + (f" | Persistence {per:.3f}" if per is not None else ""))
        print(msg)
        rows += [{"horizon_h": H, "client": title, "method": "Local", "mse": loc}] + \
                [{"horizon_h": H, "client": title, "method": m, "mse": v} for (m, _), v in zip(MUS, fl)] + \
                ([{"horizon_h": H, "client": title, "method": "Centralized", "mse": cen}] if cen is not None else []) + \
                ([{"horizon_h": H, "client": title, "method": "Persistence", "mse": per}] if per is not None else [])
    fig.tight_layout()
    for ext in ("png",):              # PNG only
        fig.savefig(OUT / f"sc1_mse_bars_h{H}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved ->", OUT / f"sc1_mse_bars_h{H}.png")
pd.DataFrame(rows).round(4).to_csv(OUT / "sc1_mse_bars_horizons.csv", index=False)
