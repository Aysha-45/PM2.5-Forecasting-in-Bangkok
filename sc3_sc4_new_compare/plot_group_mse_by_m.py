"""One district group (default Central Bangkok), group level: test MSE for every m (1..6) and every method (Local, FedAvg,
FedProx mu 0.01 / 0.1 / 1.0), mean over 4 seeds; rows = 1 h / 6 h / 24 h, columns = BMA / OpenAQ. Bars start at 0;
each bar is labelled with its MSE, the lowest MSE at each m is marked with a star. Results CSVs only, no training.
--scenario SC3 (correlation-ranked partners, sc3_new_runs_h*/) or SC4 (distance-ranked, sc4_new_final/).

    cd <project> && python3 -u sc3_sc4_new_compare/plot_group_mse_by_m.py --scenario SC3 2>&1 | tee sc3_sc4_new_compare/central_mse_by_m_SC3.log
-> sc3_sc4_new_compare/{group}_mse_by_m_{scenario}.{png,csv}
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P = Path(__file__).resolve().parent.parent
_p = argparse.ArgumentParser()
_p.add_argument("--scenario", default="SC3", choices=("SC3", "SC4"))
_p.add_argument("--group", default="Central Bangkok")
_p.add_argument("--metric", default="mse", choices=("mse", "mae"))
_p.add_argument("--style", default="bar", choices=("bar", "line"),
                help="line: MSE against m, one line per method (y-axis fitted per panel)")
_p.add_argument("--ymax", default="", help="same y-axis top for all horizons per client, e.g. 'bma=90,openaq=45'")
_p.add_argument("--label_m6", action="store_true", help="line style: write every method's value at m = 6")
_p.add_argument("--m6_from_sc3", action="store_true", help="SC4: m = 6 values taken from the SC3 runs (same inputs at m = 6)")
a = _p.parse_args()
YMAX = {k: float(v) for k, v in (x.split("=") for x in a.ymax.split(",") if x)}
COL = f"test_{a.metric}"
UNIT = r"($\mu$g/m$^3$)$^2$" if a.metric == "mse" else r"$\mu$g/m$^3$"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
METH = [("Local", "Local", "#9a9a9a"), ("FedAvg", "FedAvg", "#9ecae1"), ("FedProx 0.01", r"FedProx $\mu$=0.01", "#4292c6"),
        ("FedProx 0.1", r"FedProx $\mu$=0.1", "#2171b5"), ("FedProx 1.0", r"FedProx $\mu$=1.0", "#08306b")]
if a.scenario == "SC4":
    R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
    RES = {h: R4[R4.horizon_h == h] for h in (1, 6, 24)}
R3 = {h: pd.read_csv(P / f"sc3_new/sc3_new_runs_h{h}" / ("results_sc3_new.csv" if h == 1 else f"results_sc3_new_h{h}.csv"))
      .query("horizon_h == @h") for h in (1, 6, 24)}
if a.scenario == "SC3":
    RES = R3
elif a.m6_from_sc3:      # m = 6: SC3 and SC4 use the same 6 groups (identical inputs) -> SC4 shows the SC3 runs
    RES = {h: pd.concat([RES[h][RES[h].m != 6], R3[h][R3[h].m == 6]]) for h in RES}
rows = []
for h, r in RES.items():
    t = r[r.group == a.group]
    rows += [{"horizon_h": h, "client": c, "m": int(m), "method": meth, a.metric: v}
             for c, m, meth, v in zip(t.client, t.m, t.method, t[COL])]
T = pd.DataFrame(rows)
assert len(T) == 3 * 2 * 6 * 5, len(T)
tag = "_".join(w for w in a.group.lower().split() if w != "bangkok")      # central, ..., northern_thonburi
OUT = P / "sc3_sc4_new_compare" / (f"{tag}_{a.metric}_by_m_{a.scenario}"
                                   + ("_lines" if a.style == "line" else "")
                                   + (("_sameY" if a.style == "bar" else "_y" + "-".join(f"{v:g}" for v in YMAX.values()))
                                      if YMAX else ""))
T.pivot_table(index=["horizon_h", "client", "method"], columns="m", values=a.metric).round(3).to_csv(f"{OUT}.csv")

fig, axes = plt.subplots(3, 2, figsize=(20, 17), facecolor="white")
x, bw = np.arange(1, 7), 0.16
for i, h in enumerate((1, 6, 24)):
    for j, (c, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[i, j]
        d = T[(T.horizon_h == h) & (T.client == c)].pivot_table(index="m", columns="method", values=a.metric).reindex(x)
        best = d.idxmin(axis=1)
        top = d.values.max()
        if a.style == "line":
            MK = {"Local": ("s", "--"), "FedAvg": ("^", "-"), "FedProx 0.01": ("o", "-"), "FedProx 0.1": ("D", "-"),
                  "FedProx 1.0": ("v", "-")}
            for meth, lab, col in METH:
                mk, ls = MK[meth]
                ax.plot(x, d[meth].values, color="#555555" if meth == "Local" else col, ls=ls, marker=mk, ms=9, lw=2.6,
                        label=lab, zorder=3)
            for m in x:                                 # lowest MSE at each m: red star + its value
                v = d.loc[m, best[m]]
                ax.plot(m, v, marker="*", ms=22, color="#c0392b", markeredgecolor="white", markeredgewidth=0.8, zorder=4)
                low = c in YMAX and v < 0.15 * YMAX[c]   # near the x-axis: write the value to the right of the star
                ax.annotate(f"{v:.2f}", (m, v), xytext=(13, 0) if low else (0, -20), textcoords="offset points",
                            ha="left" if low else "center", va="center" if low else "top", fontsize=12, fontweight="bold",
                            color="#c0392b", zorder=6,
                            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85) if low else None)
            lo, hi = np.nanmin(d.values), np.nanmax(d.values); pad = 0.12 * (hi - lo)
            ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14); ax.set_xlim(0.6, 6.4)
            if c in YMAX:                               # same y-axis for every horizon of this client
                ax.set_ylim(0, YMAX[c])
                for meth, lab, col in METH:             # points above the top: pinned at the edge, value written
                    for m, v in zip(x, d[meth].values):
                        if v > YMAX[c]:
                            ax.plot(m, YMAX[c], marker="^", ms=11, color=col, clip_on=False, zorder=5)
                            ax.annotate(f"{v:.2f}", (m, YMAX[c]), xytext=(9, -4), textcoords="offset points", ha="left",
                                        va="top", fontsize=11, color="#222222", annotation_clip=False)
                            print(f"  note: {title} {h} h m{m} {meth} = {v:.2f} above y-axis top {YMAX[c]:g} (pinned at edge)")
            else:
                ax.set_ylim(lo - 1.6 * pad, hi + pad)
            if a.label_m6:                              # value of every method at m = 6, right of the last point
                ax.set_xlim(0.6, 7.05)
                y0, y1 = ax.get_ylim(); gap = 0.065 * (y1 - y0)
                pts = sorted((min(float(d.loc[6, meth]), y1), meth, col) for meth, lab, col in METH)
                ys = []
                for v, _, _ in pts:                     # push labels apart so they don't overlap
                    ys.append(max(v, ys[-1] + gap) if ys else v)
                over = ys[-1] - (y1 - 0.5 * gap)
                if over > 0:
                    ys = [y - over for y in ys]
                for (v, meth, col), y in zip(pts, ys):
                    ax.annotate(f"{float(d.loc[6, meth]):.2f}", (6, v), xytext=(6.16, y), textcoords="data", ha="left",
                                va="center", fontsize=12, fontweight="bold", color="#555555" if meth == "Local" else col,
                                arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.8, shrinkA=0, shrinkB=4), zorder=6)
            ax.tick_params(axis="y", labelsize=12)
            ax.set_ylabel(f"Test {a.metric.upper()} {UNIT}", fontsize=14)
            ax.set_title(f"{title}, {h}-hour horizon", fontsize=17, fontweight="bold")
            ax.grid(alpha=0.25, zorder=0)
            print(f"{h:2d} h {title:6s}: lowest per m -> " + ", ".join(f"m{m} {best[m]} {d.loc[m, best[m]]:.2f}" for m in x), flush=True)
            continue
        for k, (meth, lab, col) in enumerate(METH):
            xs = x + (k - 2) * bw
            v = d[meth].values
            ax.bar(xs, v, bw * 0.92, color=col, edgecolor="white", linewidth=0.6, label=lab, zorder=2)
            ymax = YMAX.get(c, top * 1.32)
            for xx, vv, m in zip(xs, v, x):
                star = best[m] == meth
                txt = f"{vv:.2f}" + (r"  $\bigstar$" if star else "")
                if vv > 0.74 * ymax:                    # tall bar: value inside the bar, below its top
                    ax.text(xx, min(vv, ymax) - ymax * 0.012, txt, rotation=90, ha="center", va="top", fontsize=10.5,
                            fontweight="bold" if star else "normal",
                            color="#222222" if meth in ("Local", "FedAvg") else "white", zorder=3)
                else:
                    ax.text(xx, vv + ymax * 0.012, txt, rotation=90, ha="center", va="bottom", fontsize=10.5,
                            fontweight="bold" if star else "normal", color="#c0392b" if star else "#222222")
                if vv > ymax:
                    print(f"  note: {title} {h} h m{m} {meth} = {vv:.2f} is above the y-axis top {ymax:g} (bar cut, value shown)")
        ax.set_xticks(x, [f"m = {m}" for m in x], fontsize=14)
        ax.set_ylim(0, YMAX.get(c, top * 1.32))
        ax.tick_params(axis="y", labelsize=12)
        ax.set_ylabel(f"Test {a.metric.upper()} {UNIT}", fontsize=14)
        ax.set_title(f"{title}, {h}-hour horizon", fontsize=17, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, zorder=0)
        loc = d["Local"]
        print(f"{h:2d} h {title:6s}: lowest per m -> " + ", ".join(f"m{m} {best[m]} {d.loc[m, best[m]]:.2f}" for m in x)
              + f" | Local {loc.min():.2f}..{loc.max():.2f}", flush=True)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=15, frameon=False,
           bbox_to_anchor=(0.5, 0.965))
part = "correlation-ranked" if a.scenario == "SC3" else "distance-ranked"
fig.suptitle(f"{a.scenario} (group level), {a.group}: test {a.metric.upper()} for every m ({part} partner groups) and every "
             f"method, mean over 4 seeds ($\\bigstar$ = lowest {a.metric.upper()} at that m"
             + (", value shown below it)" if a.style == "line" else ")"), fontsize=17, fontweight="bold", y=0.99)
if a.scenario == "SC4" and a.m6_from_sc3:
    fig.text(0.5, 0.004, "m = 6 uses all six groups in both SC3 and SC4 (identical inputs); the m = 6 values shown are those of "
             "the SC3 runs.", ha="center", va="bottom", fontsize=14, style="italic")
fig.tight_layout(rect=(0, 0.02 if a.m6_from_sc3 else 0, 1, 0.945), h_pad=2.2)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
