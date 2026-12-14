"""SC2: number of zones (of 50) where federation beats Local, per FL method, BMA and OpenAQ -- same style as the 1 h
zone-win chart in the thesis. A zone counts when the FL test MSE (mean over 4 seeds) is below the Local test MSE (mean
over 4 seeds). Fixed test data, final epoch / round, no training.
  1 h  : scenario-2/sc2_fixed_test/eval_per_zone_seed.csv (new_mse)
  6/24 h: scenario-2/sc2_fixed_test/horizons/h{H}/local_s*_{org}/, fl_s*_mu*/ (test_mse)

    cd <project> && python3 -u scenario-2/plot_sc2_zone_wins.py --horizon 6 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_zone_wins_h6.log
-> scenario-2/sc2_fixed_test/plots/sc2_zone_wins_h{H}.{png,csv}
"""
import argparse
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

_p = argparse.ArgumentParser(); _p.add_argument("--horizon", type=int, default=6, choices=(1, 6, 24))
H = _p.parse_args().horizon
F = "scenario-2/sc2_fixed_test/"
OUT = f"{F}plots/sc2_zone_wins_h{H}"
SEEDS = (7, 42, 123, 2024)
MUS = [("0", "FedAvg"), ("0.01", "FedProx\n$\\mu$ = 0.01"), ("0.1", "FedProx\n$\\mu$ = 0.1"), ("1.0", "FedProx\n$\\mu$ = 1.0")]
COL = {"bma": "#00628f", "openaq": "#d42b20"}
FS = 18                                     # every text in the figure
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
E = pd.read_csv(F + "eval_per_zone_seed.csv") if H == 1 else None


def zone_mse(org, mu):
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
fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), facecolor="white")
for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
    L = zone_mse(org, None)
    wins = [int((zone_mse(org, mu) < L).sum()) for mu, _ in MUS]
    bars = ax.bar(range(4), wins, 0.62, color=COL[org], edgecolor="#333333", linewidth=0.6)
    for b, w in zip(bars, wins):
        ax.annotate(f"{w}/50", (b.get_x() + b.get_width() / 2, w), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=FS)
    ax.set_xticks(range(4), [lab for _, lab in MUS], fontsize=FS)
    ax.set_ylim(0, 56); ax.tick_params(axis="y", labelsize=FS)
    ax.set_ylabel("Zones where federation beats local", fontsize=FS)
    ax.set_title(title, fontsize=FS, fontweight="bold")
    rows += [{"horizon_h": H, "client": title, "method": ("FedAvg" if mu == "0" else f"FedProx mu={mu}"), "zones_better": w}
             for (mu, _), w in zip(MUS, wins)]
    print(f"{title:6s} {H} h: " + " | ".join(f"mu={mu} {w}/50" for (mu, _), w in zip(MUS, wins)))
fig.tight_layout(w_pad=2)
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
