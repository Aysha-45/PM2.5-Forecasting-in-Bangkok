"""One district group, one panel per client with all three horizons together: MAE gain over
Local at m = 0 (%) against m = 0..5. Per horizon: FL (solid) and Local (dashed), same colour; FL = ONE fixed setting per
horizon at every m (FedProx mu from SC2: 0.01 at 1 h / 6 h, 0.1 at 24 h) -- not the best FL per m. Star = m with the
lowest FL error for that horizon. Mean over 4 seeds. Data: gain_vs_local_m0_mae_groups_SC3-SC4.csv (no training).
Points below the y-axis are drawn at the edge with their value written.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_group_gain_horizons_one_panel.py --group "Central Bangkok" \
        2>&1 | tee sc3_sc4_new_compare/central_gain_horizons_one_panel.log
-> sc3_sc4_new_compare/{group}_gain_horizons_one_panel_{SC3,SC4}.png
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
_p.add_argument("--group", default="Central Bangkok")
_p.add_argument("--ymin", type=float, default=-60)
_p.add_argument("--ylim", default="", help="same y-axis for BMA and OpenAQ, e.g. '-60,20'; default: own range per client")
_p.add_argument("--mu", default="sc2", choices=("sc2", "0.01", "0.1", "1.0"),
                help="sc2: mu per horizon (0.01 at 1 h / 6 h, 0.1 at 24 h); a value: that mu at every horizon (0.01 = "
                     "SC2 1-hour optimum)")
a = _p.parse_args()
MU = {1: "FedProx 0.01", 6: "FedProx 0.01", 24: "FedProx 0.1"} if a.mu == "sc2" else {h: f"FedProx {a.mu}" for h in (1, 6, 24)}
FLLAB = ("FL (FedProx, $\\mu$ from SC2: 0.01 at 1 h / 6 h, 0.1 at 24 h)" if a.mu == "sc2" else
         f"FL (FedProx $\\mu$ = {a.mu} at every horizon: SC2 1-hour optimum)" if a.mu == "0.01" else f"FL (FedProx $\\mu$ = {a.mu})")
HC = {1: "#2a78d6", 6: "#e8822d", 24: "#7b3fa0"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
D = pd.read_csv(P / "sc3_sc4_new_compare/gain_vs_local_m0_mae_groups_SC3-SC4.csv")
D = D[D.group == a.group]
assert len(D), a.group
tag = "_".join(w for w in a.group.lower().split() if w != "bangkok")
x = np.arange(6)
for sc in ("SC3", "SC4"):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), facecolor="white")
    LIM = {}
    for ax, (org, title) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax.axhline(0, color="black", lw=1.0, zorder=1)
        pinned, lo, hi = {}, -5.0, 5.0
        for h in (1, 6, 24):
            d = D[(D.scenario == sc) & (D.client == org) & (D.horizon_h == h)]
            for meth, ls, mk in ((MU[h], "-", "o"), ("Local", "--", "s")):
                s = d[d.method == meth].set_index("m").sort_index()
                g = s.gain_pct_vs_local_m0.reindex(x).values
                hi, lo = max(hi, np.nanmax(g)), min(lo, np.nanmin(g))
                ax.plot(x, np.maximum(g, a.ymin), color=HC[h], ls=ls, marker=mk, ms=8, lw=2.6 if ls == "-" else 2.0,
                        alpha=1 if ls == "-" else 0.8, zorder=3)
                for m, v in zip(x, g):
                    if v < a.ymin:
                        pinned.setdefault(m, []).append((v, HC[h]))
                if meth != "Local":                      # star: lowest FL error over m = 0..5
                    bm = int(s["mae"].idxmin())
                    ax.plot(bm, max(g[bm], a.ymin), marker="*", ms=22, color=HC[h], markeredgecolor="black",
                            markeredgewidth=0.9, zorder=5)
                    print(f"{sc} {a.group} {title:6s} {h:2d} h {meth}: gain % m0..5 = " + " ".join(f"{v:+.1f}" for v in g)
                          + f" | lowest FL MAE at m = {bm} ({s['mae'][bm]:.3f})")
                else:
                    print(f"{sc} {a.group} {title:6s} {h:2d} h Local       : gain % m0..5 = " + " ".join(f"{v:+.1f}" for v in g))
        LIM[ax] = (max(np.floor((lo - 4) / 10) * 10, a.ymin), np.ceil((hi + 6) / 10) * 10)   # own y-range per client
        for m, L in pinned.items():
            for k, (v, col) in enumerate(sorted(L)):
                ax.annotate(f"{v:.0f} %", (m, a.ymin), xytext=(8, 10 + 17 * k), textcoords="offset points", fontsize=12,
                            fontweight="bold", color=col, annotation_clip=False, zorder=6,
                            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(-0.3, 5.3)
        ax.tick_params(axis="y", labelsize=13); ax.grid(alpha=0.25)
        ax.set_title(f"{title}", fontsize=19, fontweight="bold")
        ax.set_ylabel("MAE gain over Local at m = 0 (%)", fontsize=15)
        ax.text(0.02, 0.97, "above 0: better than Local at m = 0", transform=ax.transAxes, va="top", fontsize=12.5,
                color="#2d6a2d")
    for ax in axes:
        ax.set_ylim(*(tuple(float(v) for v in a.ylim.split(",")) if a.ylim else LIM[ax]))
    hand = [Line2D([], [], color=HC[h], lw=2.6, label=f"{h}-hour horizon") for h in (1, 6, 24)]
    hand += [Line2D([], [], color="#555555", lw=2.6, marker="o", label=FLLAB),
             Line2D([], [], color="#555555", lw=2.0, ls="--", marker="s", label="Local"),
             Line2D([], [], ls="", marker="*", ms=18, color="#bbbbbb", markeredgecolor="black", label="lowest FL error (best m)")]
    fig.legend(handles=hand, loc="upper center", ncol=3, fontsize=13.5, frameon=False, bbox_to_anchor=(0.5, 0.955))
    part = "correlation-ranked" if sc == "SC3" else "distance-ranked"
    fig.suptitle(f"{sc} ({part} partner groups), {a.group}: MAE gain over Local at m = 0 for every m and horizon, "
                 "mean over 4 seeds", fontsize=17, fontweight="bold", y=0.995)
    fig.text(0.5, 0.005, ("Same FL setting at every m (one per horizon). " if a.mu == "sc2" else
                          f"Same FL setting (FedProx mu = {a.mu}) at every m and every horizon. ") + "m = number of other district groups whose average "
             "PM$_{2.5}$ is added; m = 0 is the same run for SC3 and SC4. Points below the axis: drawn at the edge, value written.",
             ha="center", fontsize=12, style="italic")
    fig.tight_layout(rect=(0, 0.03, 1, 0.875), w_pad=2.5)
    OUT = P / "sc3_sc4_new_compare" / (f"{tag}_gain_horizons_one_panel_{sc}.png" if a.mu == "sc2" else f"{tag}_gain_horizons_one_panel_mu{a.mu}_{sc}.png")
    fig.savefig(OUT, dpi=220, facecolor="white")          # PNG only
    plt.close(fig)
    print("saved ->", OUT)
