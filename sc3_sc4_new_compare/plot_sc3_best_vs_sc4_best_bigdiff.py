"""SC3 new vs SC4 new (GROUP level), each scenario at ITS OWN best FL setting and best m per group and client (test MAE,
mean over 4 seeds). For 1 h, 6 h and 24 h: reproduce the forecasts from the saved round_50.pt weights (NO training,
mean over seeds, value H hours ahead), measure |SC3 - SC4| over the test period and find the 168 h week where they differ
most. Plots the TOP_N group/client/horizon cases with the largest week gap (observed + SC3 + SC4 on the same axes).
Check: each seed's reproduced test MAE equals the saved per_location_fedavg_summary.csv value.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_best_vs_sc4_best_bigdiff.py \
        2>&1 | tee sc3_sc4_new_compare/sc3_best_vs_sc4_best_bigdiff.log
-> sc3_sc4_new_compare/sc3_best_vs_sc4_best_bigdiff.{png,csv}
"""
import argparse, os, sys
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
_p.add_argument("--sc3_data", default=str(P / "sc3_new/data/group"))
_p.add_argument("--sc4_data", default=str(P / "sc4_new/data/group"))
_p.add_argument("--top", type=int, default=6)
_p.add_argument("--week", default="", help="START date (e.g. 2026-01-13): plot ALL 12 panels of --horizon in that 168 h window")
_p.add_argument("--horizon", type=int, default=6, choices=(1, 6, 24), help="used only with --week")
a = _p.parse_args()
FL = {"FedAvg": "0", "FedProx 0.01": "0.01", "FedProx 0.1": "0.1", "FedProx 1.0": "1.0"}
SEEDS, HOURS = (7, 42, 123, 2024), 168
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
checks, rows, cache, skipped = [], [], {}, []


def local(f):                                   # False if the file is an iCloud-only placeholder (SF_DATALESS)
    return Path(f).exists() and not (os.stat(f).st_flags & 0x40000000)


class Missing(Exception):
    pass


def res(sc, H):
    if sc == "SC4":
        return R4[R4.horizon_h == H]
    r = pd.read_csv(P / "sc3_new" / f"sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
    return r[r.horizon_h == H]


def forecast(sc, H, org, gi, slug, m, mu):
    p = sc.lower(); sfx = "" if H == 1 else f"_h{H}"
    D = Path(a.sc3_data if sc == "SC3" else a.sc4_data)
    RUNS = P / "sc3_new" / f"sc3_new_runs_h{H}" / "runs" if sc == "SC3" else P / "sc4_new/sc4_new_final/runs"
    W = D / f"{p}_m{m}{sfx}"
    tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    out = []
    for s in SEEDS:
        R = RUNS / f"{p}_m{m}" / f"h{H}" / f"fl_s{s}_mu{mu}"
        if not local(R / f"{org}_weights" / slug / "round_50.pt"):
            raise Missing(f"{R.relative_to(P)}/{org}_weights/{slug}/round_50.pt")
        n = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
        n.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); n.eval()
        with torch.no_grad():
            Pr = n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
        if not local(R / "per_location_fedavg_summary.csv"):
            out.append(Pr[:, -1]); continue                # check skipped for this seed (summary in iCloud only)
        S = pd.read_csv(R / "per_location_fedavg_summary.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        out.append(Pr[:, -1])
    tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    return np.mean(out, 0), np.where(MSK[:, -1], OBS[:, -1], np.nan), tt


for H in ((a.horizon,) if a.week else (1, 6, 24)):
    RS = {sc: res(sc, H) for sc in ("SC3", "SC4")}
    for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
        for org, title in (("bma", "BMA"), ("openaq", "OpenAQ")):
            best, f = {}, {}
            for sc in RS:
                t = RS[sc]; t = t[(t.group == grp) & (t.client == org) & t.method.isin(FL)]
                r = t.loc[t.test_mae.idxmin()]; best[sc] = (r.method, int(r.m), float(r.test_mae))
                try:
                    f[sc] = forecast(sc, H, org, gi, slug, int(r.m), FL[r.method])
                except Missing as ex:
                    f = None; skipped.append(f"{H} h {title} {grp}: {ex}"); break
            if f is None:
                print(f"{H:2d} h {title:6s} {grp}: SKIPPED (iCloud-only weights)", flush=True); continue
            o, tt = f["SC3"][1], f["SC3"][2]
            d = np.abs(f["SC3"][0] - f["SC4"][0]); g = pd.Series(d).rolling(HOURS).mean().values
            e = int(np.nanargmax(g)) + 1
            if a.week:
                e = int(np.searchsorted(tt, pd.Timestamp(a.week))) + HOURS
            w = slice(e - HOURS, e); ok = ~np.isnan(o[w])
            cache[(H, title, grp)] = (f["SC3"][0], f["SC4"][0], o, tt, e - HOURS, e)
            rows.append({"H": H, "client": title, "group": grp,
                         "sc3": f"{best['SC3'][0]} m={best['SC3'][1]}", "sc3_mae": round(best["SC3"][2], 3),
                         "sc4": f"{best['SC4'][0]} m={best['SC4'][1]}", "sc4_mae": round(best["SC4"][2], 3),
                         "mean_gap": round(float(d.mean()), 2), "week_gap": round(float(g[e - 1]), 2),
                         "max_hour_gap": round(float(d.max()), 1),
                         "week": f"{str(tt[e - HOURS])[:10]}..{str(tt[e - 1])[:10]}",
                         "week_mae_sc3": round(float(np.abs(f["SC3"][0][w] - o[w])[ok].mean()), 2),
                         "week_mae_sc4": round(float(np.abs(f["SC4"][0][w] - o[w])[ok].mean()), 2),
                         "week_gap_fixed": round(float(d[w].mean()), 2), "week_max_hour": round(float(d[w].max()), 1)})
            print(pd.DataFrame(rows[-1:]).to_string(index=False, header=len(rows) == 1), flush=True)

T = pd.DataFrame(rows)
OUT = P / "sc3_sc4_new_compare" / ("sc3_best_vs_sc4_best_bigdiff" if not a.week else f"sc3_best_vs_sc4_best_h{a.horizon}_week_{a.week}")
T.to_csv(f"{OUT}.csv", index=False)
top = (T if a.week else T.sort_values("week_gap", ascending=False).head(a.top)).reset_index(drop=True)
if a.week:
    print(T[["client", "group", "sc3", "sc4", "week_mae_sc3", "week_mae_sc4", "week_gap_fixed", "week_max_hour"]].to_string(index=False))
print(f"\nTop {a.top} by week gap (ug/m3):\n{top.to_string(index=False)}")
nr = (len(top) + 1) // 2
fig, axes = plt.subplots(nr, 2, figsize=(16, 3.9 * nr + 0.6), facecolor="white", squeeze=False)
for k, r in top.iterrows():
    f3, f4, o, tt, s0, e = cache[(r.H, r.client, r.group)]
    ax = axes[k // 2, k % 2]
    ax.plot(tt[s0:e], o[s0:e], color="black", lw=1.7, label="Observed")
    ax.plot(tt[s0:e], f3[s0:e], color="#2a78d6", lw=1.6, ls="--", label=f"SC3 (correlation), MAE {r.sc3_mae:.2f}" + (f" (week {r.week_mae_sc3:.2f})" if a.week else ""))
    ax.plot(tt[s0:e], f4[s0:e], color="#e8822d", lw=1.6, ls="--", label=f"SC4 (distance), MAE {r.sc4_mae:.2f}" + (f" (week {r.week_mae_sc4:.2f})" if a.week else ""))
    ax.set_title(f"{r.client}, {r.group}, {r.H}-hour ahead\nSC3: {r.sc3}  |  SC4: {r.sc4}".replace("FedProx ", "FedProx $\\mu$="),
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, np.nanmax(np.r_[o[s0:e], f3[s0:e], f4[s0:e]]) * 1.35)
    ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=11)
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
for k in range(len(top), nr * 2):
    axes[k // 2, k % 2].axis("off")
fig.suptitle("SC3 vs SC4 (group level), each at its own best FL setting and best m: test weeks with the largest "
             "forecast difference (mean over 4 seeds)", fontsize=14.5, fontweight="bold", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.3)
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
print(f"skipped {len(skipped)} cases (iCloud-only weights):"); print("\n".join(skipped))
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", f"{OUT}.png/.csv")
