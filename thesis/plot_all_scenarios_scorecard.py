"""All-scenario scorecard: cell = % MSE reduction of FL vs Local, colour green (FL better) /
red (Local better), capped colour at +-30 %, true value written. Rows SC1-SC4 x client, columns 1/6/24 h. Same data as
plot_all_scenarios_gain_bars.py. Times New Roman 25. No training.
    python3 -u thesis/plot_all_scenarios_scorecard.py 2>&1 | tee thesis/all_scenarios_scorecard.log
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(__file__).resolve().parent; FS = 25
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix"})
A = pd.read_csv(P / "table_sc1_sc2.csv")
G = pd.read_csv(P / "table_sc3_sc4_all_m_per_group.csv"); G = G[G.m == 1].groupby(["scenario", "client", "horizon_h", "method"]).test_mse.mean()
V = {(r.scenario, r.client, r.horizon_h): 100 * (r.Local_mse - r.FL_mse) / r.Local_mse for _, r in A.iterrows()}
for sc in ("SC3", "SC4"):
    for c, cl in (("bma", "BMA"), ("openaq", "OpenAQ")):
        for h in (1, 6, 24):
            l, f = G[(sc, c, h, "Local")], G[(sc, c, h, "FedProx 0.1")]; V[(sc, cl, h)] = 100 * (l - f) / l
ROWS = [("SC1", "SC1 city-wide (FedAvg)"), ("SC2", "SC2 50 zones (FedProx)"), ("SC3", "SC3 correlated groups"), ("SC4", "SC4 nearest groups")]
labels, M = [], []
for sc, nm in ROWS:
    for cl in ("BMA", "OpenAQ"):
        labels.append(f"{nm} · {cl}"); M.append([V[(sc, cl, h)] for h in (1, 6, 24)])
M = np.array(M)
fig, ax = plt.subplots(figsize=(16, 13), facecolor="white")
ax.imshow(np.clip(M, -30, 30), cmap="RdYlGn", vmin=-30, vmax=30, aspect="auto")
for i in range(M.shape[0]):
    for j in range(3):
        ax.text(j, i, f"{M[i, j]:+.0f}%", ha="center", va="center", fontsize=FS, fontweight="bold",
                color="white" if abs(M[i, j]) > 22 else "black")
for y in (1.5, 3.5, 5.5): ax.axhline(y, color="white", lw=6)
ax.set_xticks(range(3), ["1-hour", "6-hour", "24-hour"], fontsize=FS); ax.xaxis.tick_top()
ax.set_yticks(range(len(labels)), labels, fontsize=FS)
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
fig.text(0.5, 0.01, "MSE reduction of FL vs Local (%): green = FL better, red = Local better.\nSC3/SC4: m = 1, mean over 6 zone groups. Mean over 4 seeds.",
         ha="center", fontsize=FS * 0.8, style="italic")
fig.tight_layout(rect=(0, 0.07, 1, 1))
OUT = P / "all_scenarios_scorecard.png"; fig.savefig(OUT, dpi=200, facecolor="white"); print("saved ->", OUT)
