"""SC3 new vs SC4 new (GROUP level): find, per district group and client, a near-best m whose SC3 (correlation-ranked
partner groups) and SC4 (distance-ranked partner groups) forecasts DIFFER most, and the test week where they differ
most; plot observed + SC3 forecast + SC4 forecast on the same axes. FedProx mu = 0.01 (best FL setting at 1 h
and 6 h), mean over 4 seeds, saved round_50.pt weights, NO training.
Candidates: m = 1..4 with different partner sets (m 5, 6 = identical inputs); near-best = test MAE (whole period, results
CSV) within TOL of that scenario's best m for the group (1 h 0.05, 6 h 0.15 ug/m3). Pick: largest mean |SC3 - SC4|
over the test period; window: the 168 h with the largest mean gap. Check: reproduced seed MAE == saved summary.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_new_diff_pattern.py --sc3_data D3 --sc4_data D4 --horizon 6 \
        2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_new_diff_h6.log
-> sc3_sc4_new_compare/sc3_vs_sc4_new_diff_h{H}.{png,csv}
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "sc4_new/code"))
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

_p = argparse.ArgumentParser()
_p.add_argument("--horizon", type=int, default=6, choices=(1, 6))
_p.add_argument("--sc3_data", default=str(P / "sc3_new/data/group"))
_p.add_argument("--sc4_data", default=str(P / "sc4_new/data/group"))
a = _p.parse_args()
H, MU, TOL = a.horizon, "0.01", {1: 0.05, 6: 0.15}[a.horizon]
SFX = "" if H == 1 else f"_h{H}"
R3 = pd.read_csv(P / "sc3_new" / f"sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
SC = {"SC3": (R3[R3.horizon_h == H], Path(a.sc3_data), P / "sc3_new" / f"sc3_new_runs_h{H}" / "runs", "sc3"),
      "SC4": (R4[R4.horizon_h == H], Path(a.sc4_data), P / "sc4_new/sc4_new_final/runs", "sc4")}
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
SEEDS, HOURS = (7, 42, 123, 2024), 168
AB = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
      "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
checks = []


def partners(sc, m, org, grp):
    t = (SC[sc][1] / f"{SC[sc][3]}_m{m}" / f"partners_{org}.txt").read_text().strip().splitlines()
    return dict(l.split(": ", 1) for l in t)[grp].split(", ")


def forecast(sc, org, gi, slug, m):
    _, D, RUNS, p = SC[sc]; W = D / f"{p}_m{m}{SFX}"
    tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    out = []
    for s in SEEDS:
        R = RUNS / f"{p}_m{m}" / f"h{H}" / f"fl_s{s}_mu{MU}"
        n = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
        n.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); n.eval()
        with torch.no_grad():
            Pr = n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
        S = pd.read_csv(R / "per_location_fedavg_summary.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        out.append(Pr[:, -1])
    tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    return np.mean(out, 0), np.where(MSK[:, -1], OBS[:, -1], np.nan), tt


rows = []
fig, axes = plt.subplots(6, 2, figsize=(16, 21), facecolor="white")
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        mae = {sc: SC[sc][0][(SC[sc][0].group == grp) & (SC[sc][0].client == org) & (SC[sc][0].method == f"FedProx {MU}")]
               .set_index("m").test_mae for sc in SC}
        best = {sc: mae[sc].min() for sc in SC}
        cand = [m for m in (1, 2, 3, 4) if set(partners("SC3", m, org, grp)) != set(partners("SC4", m, org, grp))
                and all(mae[sc][m] <= best[sc] + TOL for sc in SC)]
        if not cand:                                   # no near-best m with different partners: closest to the tolerance
            cand = [min((m for m in (1, 2, 3, 4) if set(partners("SC3", m, org, grp)) != set(partners("SC4", m, org, grp))),
                        key=lambda m: max(mae[sc][m] - best[sc] for sc in SC))]
        res = {}
        for m in cand:
            f3, o, tt = forecast("SC3", org, gi, slug, m); f4, _, _ = forecast("SC4", org, gi, slug, m)
            res[m] = (np.abs(f3 - f4).mean(), f3, f4, o, tt)
        m = max(res, key=lambda k: res[k][0]); gap, f3, f4, o, tt = res[m]
        g = pd.Series(np.abs(f3 - f4)).rolling(HOURS).mean().values
        e = int(np.nanargmax(g)) + 1; s0 = e - HOURS
        ax = axes[gi, j]
        ax.plot(tt[s0:e], o[s0:e], color="black", lw=1.7, label="Observed")
        ax.plot(tt[s0:e], f3[s0:e], color="#2a78d6", lw=1.6, ls="--", label=f"SC3 (correlation), MAE {mae['SC3'][m]:.2f}")
        ax.plot(tt[s0:e], f4[s0:e], color="#e8822d", lw=1.6, ls="--", label=f"SC4 (distance), MAE {mae['SC4'][m]:.2f}")
        p3 = ", ".join(AB[x] for x in partners("SC3", m, org, grp)); p4 = ", ".join(AB[x] for x in partners("SC4", m, org, grp))
        ax.set_title(f"{title}, {grp}, FedProx $\\mu$={MU}, m = {m}\nSC3 partners: {p3}  |  SC4 partners: {p4}",
                     fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[s0:e], f3[s0:e], f4[s0:e]]) * 1.35)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=10.5)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        ax.legend(loc="upper right", fontsize=10, frameon=False, ncol=1)
        rows.append({"group": grp, "client": title, "m": m, "sc3_partners": p3, "sc4_partners": p4,
                     "sc3_mae": round(mae["SC3"][m], 3), "sc4_mae": round(mae["SC4"][m], 3),
                     "sc3_best_mae": round(best["SC3"], 3), "sc4_best_mae": round(best["SC4"], 3),
                     "mean_gap_test": round(gap, 3), "window_mean_gap": round(float(g[e - 1]), 3),
                     "window_start": str(tt[s0])[:16], "window_end": str(tt[e - 1])[:16]})
        print(f"{grp:18s} {title:6s}: m = {m}  SC3 MAE {mae['SC3'][m]:.3f} (best {best['SC3']:.3f}) | SC4 MAE {mae['SC4'][m]:.3f} "
              f"(best {best['SC4']:.3f}) | gap mean {gap:.2f}, window {g[e - 1]:.2f}  {str(tt[s0])[:10]} - {str(tt[e - 1])[:10]}",
              flush=True)
fig.suptitle(f"SC3 vs SC4 (group level), {H}-hour horizon: forecasts with correlation- vs distance-ranked partner groups "
             f"(near-best m, test week with the largest difference, mean over 4 seeds)", fontsize=14, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.3)
OUT = P / "sc3_sc4_new_compare" / f"sc3_vs_sc4_new_diff_h{H}"
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", f"{OUT}.png/.csv")
