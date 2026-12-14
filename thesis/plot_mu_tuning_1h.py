"""mu tuning at the 1-hour horizon. Per scenario (SC1 city-wide, SC2 50 zones) and
client: test MSE of Centralized, Local, FedAvg (mu = 0) and FedProx mu = 0.01 / 0.1 / 1.0. The selected setting
(SC1: mu = 0, SC2: mu = 0.1; lowest FL MSE for both clients) is outlined and marked. Mean over 4 seeds (SC2: and 50
zones). Data: thesis/final_results_table.csv. No training.

    cd <project> && python3 -u thesis/plot_mu_tuning_1h.py 2>&1 | tee thesis/mu_tuning_1h.log
-> thesis/mu_tuning_1h_{SC1,SC2}.png
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent.parent
FS = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
T = pd.read_csv(P / "thesis/final_results_table.csv")
METH = [("Centralized", "Centralized", "#D93025"), ("Local", "Local", "#a6a6a6"),
        ("FedAvg", "FedAvg\n($\\mu$ = 0)", "#9DC3E6"), ("FedProx 0.01", "FedProx\n($\\mu$ = 0.01)", "#6BAED6"),
        ("FedProx 0.1", "FedProx\n($\\mu$ = 0.1)", "#3182BD"), ("FedProx 1.0", "FedProx\n($\\mu$ = 1.0)", "#08519C")]
SEL = {"SC1": "FedAvg", "SC2": "FedProx 0.1"}
TIT = {"SC1": "Scenario 1 (city-wide)", "SC2": "Scenario 2 (50 zones)"}
for sc in ("SC1", "SC2"):
    fig, axes = plt.subplots(1, 2, figsize=(26, 9), facecolor="white")
    for ax, (org, cl) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
        d = T[(T.scenario == sc) & (T.horizon_h == 1) & (T.client == org)].set_index("method").mse
        v = [float(d[m]) for m, _, _ in METH]
        top = {"SC1": 10.0, "SC2": 60.0}[sc]                  # same y-axis for both clients
        bars = ax.bar(range(6), v, 0.65, color=[c for _, _, c in METH], edgecolor="white", zorder=2)
        for k, ((m, _, _), b, x) in enumerate(zip(METH, bars, v)):
            sel = m == SEL[sc]
            if sel:
                b.set_edgecolor("black"); b.set_linewidth(3.5)
            ax.text(k, x + top * 0.015, f"{x:.2f}", ha="center", va="bottom", fontsize=FS * 0.85,
                    fontweight="bold" if sel else "normal", zorder=3)
        ax.set_xticks(range(6), [l for _, l, _ in METH], fontsize=FS * 0.7)
        ax.set_ylim(0, top); ax.tick_params(axis="y", labelsize=FS * 0.85); ax.grid(axis="y", alpha=0.25, zorder=0)
        ax.set_title(f"{cl}, 1-hour horizon", fontsize=FS, fontweight="bold")
        if org == "bma":
            ax.set_ylabel(r"Test MSE ($\mu$g/m$^3$)$^2$", fontsize=FS * 0.9)
        print(f"{sc} {cl:6s} 1 h: " + " | ".join(f"{m} {x:.3f}" for (m, _, _), x in zip(METH, v)))
    sel_txt = "FedAvg ($\\mu$ = 0)" if sc == "SC1" else "FedProx ($\\mu$ = 0.1)"
    fig.text(0.5, 0.005, f"{TIT[sc]}. Selected setting (outlined, bold value): {sel_txt}, the lowest federated MSE for both clients, "
             "kept fixed for 6 and 24 hours. Mean over 4 seeds" + (" and 50 zones." if sc == "SC2" else "."),
             ha="center", fontsize=FS * 0.72, style="italic")
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=2)
    OUT = P / "thesis" / f"mu_tuning_1h_{sc}.png"
    fig.savefig(OUT, dpi=200, facecolor="white")          # PNG only
    print("saved ->", OUT)
