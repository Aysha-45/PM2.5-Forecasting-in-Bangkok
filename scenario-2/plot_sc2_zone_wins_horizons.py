"""SC2: number of zones (of 50) where federation beats Local, per FL method, at 1 h / 6 h / 24 h in one figure: top row
BMA, bottom row OpenAQ, same bar style as the thesis zone-win chart. A zone counts when the FL test MSE (mean over 4
seeds) is below the Local test MSE (mean over 4 seeds). Saved results only (original runs), no training:
  1 h  : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse)
  6/24 h: scenario-2/sc2_fixed_test/horizons/h{H}/local_s*_{org}/, fl_s*_mu*/ (test_mse)

    cd <project> && python3 -u scenario-2/plot_sc2_zone_wins_horizons.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_zone_wins_horizons.log
-> scenario-2/sc2_fixed_test/plots/sc2_zone_wins_horizons.{png,csv}
"""
import argparse
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

F = "scenario-2/sc2_fixed_test/"
_p = argparse.ArgumentParser()
_p.add_argument("--fixed", default="", help="mu fixed from the 1 h tuning: 1 h shows all mu with this one in a "
                "different colour; 6 h / 24 h only this one")
a = _p.parse_args()
OUT = f"{F}plots/sc2_zone_wins_horizons" + (f"_fixed_mu{a.fixed}" if a.fixed else "")
HI = {"bma": "#f39c12", "openaq": "#f39c12"}         # colour of the fixed setting
SEEDS = (7, 42, 123, 2024)
MUS = [("0", "FedAvg"), ("0.01", "FedProx\n$\\mu$ = 0.01"), ("0.1", "FedProx\n$\\mu$ = 0.1"), ("1.0", "FedProx\n$\\mu$ = 1.0")]
COL = {"bma": "#00628f", "openaq": "#d42b20"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
E = pd.read_csv(F + "eval_per_zone_seed.csv")


def zone_mse(H, org, mu):
    if H == 1:
        m = "Local" if mu is None else ("FedAvg mu=0" if mu == "0" else f"FedProx mu={mu}")
        d = E[(E.org == org) & (E.method == m)]
        assert d.seed.nunique() == 4 and d.zone.nunique() == 50
        return d.groupby("zone").new_mse.mean()
    if mu is None:
        v = [pd.read_csv(F + f"horizons/h{H}/local_s{s}_{org}/{org}_local_per_district_mae.csv").set_index("district").test_mse
             for s in SEEDS]
    else:
        v = []
        for s in SEEDS:
            d = pd.read_csv(F + f"horizons/h{H}/fl_s{s}_mu{mu}/per_location_fedavg_summary.csv")
            v.append(d[d.org == org].set_index("location").test_mse)
    assert all(len(x) == 50 for x in v)
    return sum(v) / 4


rows = []
fig, axes = plt.subplots(2, 3, figsize=(16, 10), facecolor="white")
for j, H in enumerate((1, 6, 24)):
    for i, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        ax = axes[i, j]
        L = zone_mse(H, org, None)
        sel = [(mu, lab) for mu, lab in MUS if not a.fixed or H == 1 or mu == a.fixed]
        wins = [int((zone_mse(H, org, mu) < L).sum()) for mu, _ in sel]
        cols = [HI[org] if a.fixed and mu == a.fixed else COL[org] for mu, _ in sel]
        bars = ax.bar(range(len(sel)), wins, 0.62 if len(sel) > 1 else 0.5, color=cols, edgecolor="#333333", linewidth=0.6)
        if len(sel) == 1:
            ax.set_xlim(-1.2, 1.2)
        for b, w in zip(bars, wins):
            ax.annotate(f"{w}/50", (b.get_x() + b.get_width() / 2, w), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=15)
        ax.set_xticks(range(len(sel)), [lab + ("\n(fixed from 1 h)" if len(sel) == 1 else "") for _, lab in sel], fontsize=15)
        ax.set_ylim(0, 56); ax.tick_params(axis="y", labelsize=15)
        if j == 0:
            ax.set_ylabel("Zones where federation beats local", fontsize=16)
        ax.set_title(f"{title}, {H}-hour horizon", fontsize=17, fontweight="bold")
        rows += [{"horizon_h": H, "client": title, "method": ("FedAvg" if mu == "0" else f"FedProx mu={mu}"),
                  "zones_better": w} for (mu, _), w in zip(sel, wins)]
        print(f"{title:6s} {H:>2d} h: " + " | ".join(f"mu={mu} {w}/50" for (mu, _), w in zip(sel, wins)))
# fig.suptitle("SC2: zones where federation beats Local (all 50 zones)", fontsize=15, fontweight="bold")
fig.tight_layout(h_pad=2, w_pad=2)
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
