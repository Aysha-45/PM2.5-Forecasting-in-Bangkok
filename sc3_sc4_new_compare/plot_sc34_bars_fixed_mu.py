"""SC3 / SC4 test MSE as bars, same layout as the SC1 / SC2 horizon grids (rows = BMA / OpenAQ, columns = 1 / 6 / 24 h),
with ONE FL setting at every horizon: FedProx mu = 0.01, the SC2 1-hour optimum. At each m = 0..5: Local bar
(grey) and FL bar (blue). Along m = effect of neighbour groups; grey vs blue = effect of the other organisation.
Mean over the 6 district groups ('ALL 6') and 4 seeds; m = 0 is one run shared by SC3 and SC4. Lowest bar per panel:
bold red label. No training (gain_vs_local_m0.csv = results CSVs).

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc34_bars_fixed_mu.py 2>&1 | tee sc3_sc4_new_compare/sc34_bars_mu0.01.log
-> sc3_sc4_new_compare/{SC3,SC4}_bars_mu0.01_mse.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

P = Path(__file__).resolve().parent.parent
FL = "FedProx 0.01"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / "sc3_sc4_new_compare/gain_vs_local_m0.csv")
TOP = {h: float(np.ceil(D[(D.horizon_h == h) & D.method.isin([FL, "Local"])].mse.max() * 1.18 / 5) * 5) for h in (1, 6, 24)}
GREY, BLUE = "#a6a6a6", "#2E75B6"
x, bw = np.arange(6), 0.38
for sc in ("SC3", "SC4"):
    fig, axes = plt.subplots(2, 3, figsize=(17, 9.4), facecolor="white")
    for j, h in enumerate((1, 6, 24)):
        for i, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
            ax = axes[i, j]
            d = D[(D.scenario == sc) & (D.client == org) & (D.horizon_h == h)].pivot_table(index="m", columns="method",
                                                                                         values="mse").reindex(x)
            L, F = d["Local"].values, d[FL].values
            best = min(L.min(), F.min())
            for xs, v, col in ((x - bw / 2, L, GREY), (x + bw / 2, F, BLUE)):
                ax.bar(xs, v, bw * 0.95, color=col, edgecolor="white", linewidth=0.6, zorder=2)
                for xx, vv in zip(xs, v):
                    isb = np.isclose(vv, best)
                    ax.text(xx, vv + TOP[h] * 0.012, f"{vv:.2f}", rotation=90, ha="center", va="bottom", fontsize=10.5,
                            fontweight="bold" if isb else "normal", color="#c0392b" if isb else "#222222", zorder=3)
            ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=13)
            ax.set_ylim(0, TOP[h]); ax.tick_params(axis="y", labelsize=13); ax.grid(axis="y", alpha=0.25, zorder=0)
            ax.set_title(f"{title}, {h}-hour horizon", fontsize=17, fontweight="bold")
            if j == 0:
                ax.set_ylabel(r"Mean group test MSE ($\mu$g/m$^3$)$^2$", fontsize=14)
            print(f"{sc} {title:6s} {h:2d} h: Local {' '.join(f'{v:.2f}' for v in L)} | FL {' '.join(f'{v:.2f}' for v in F)}"
                  f" | lowest {'FL' if F.min() <= L.min() else 'Local'} m = {int(np.argmin(F) if F.min() <= L.min() else np.argmin(L))}")
    fig.legend(handles=[Patch(color=GREY, label="Local"), Patch(color=BLUE, label="FL (FedProx $\\mu$ = 0.01, SC2 1-hour optimum)"),
                        Patch(color="white", label="red bold value = lowest MSE in the panel")],
               loc="upper center", ncol=3, fontsize=15, frameon=False, bbox_to_anchor=(0.5, 1.0))
    part = "correlation-ranked" if sc == "SC3" else "distance-ranked"
    fig.text(0.5, 0.005, f"{sc}: m = number of other district groups ({part}) whose average PM$_{{2.5}}$ is added; m = 0 = no partner "
             "groups (same run for SC3 and SC4). Mean over the 6 district groups and 4 seeds.", ha="center", fontsize=12.5,
             style="italic")
    fig.tight_layout(rect=(0, 0.025, 1, 0.95), h_pad=1.6, w_pad=1.4)
    OUT = P / "sc3_sc4_new_compare" / f"{sc}_bars_mu0.01_mse.png"
    fig.savefig(OUT, dpi=250, facecolor="white")          # PNG only
    plt.close(fig)
    print("saved ->", OUT)
