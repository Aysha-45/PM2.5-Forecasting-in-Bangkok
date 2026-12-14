"""SC3 / SC4 (group level), 1 h: observed vs FedProx (mu = 0.1) vs Local forecast for the 6 district groups in a
chosen date window (default 14-18 Jan 2026, the mid-January pollution episode), m = 1. Forecast = mean over 4 seeds of
the saved final models (FL round_50.pt, Local final model); no training. Panel title: MAE of each method over the
window (seed-mean forecast). Check: each seed's reproduced whole-test MAE equals the saved result.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_window_fl_vs_local_h1.py --scenario SC3 --client bma \
        2>&1 | tee sc3_sc4_new_compare/window_fl_vs_local_h1_SC3_bma_m1_0114-0118.log
-> sc3_sc4_new_compare/window_fl_vs_local_h1_{scenario}_{client}_m{m}_{start}-{end}.{png,csv}
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

P = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(P / "sc3_new/code"))
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

_p = argparse.ArgumentParser()
_p.add_argument("--scenario", default="SC3", choices=("SC3", "SC4"))
_p.add_argument("--client", default="bma", choices=("bma", "openaq"))
_p.add_argument("--m", type=int, default=1, choices=range(1, 6))
_p.add_argument("--mu", default="0.1")
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
_p.add_argument("--start", default="2026-01-14"); _p.add_argument("--end", default="2026-01-18")
a = _p.parse_args()
SC, org, m, mu = a.scenario, a.client, a.m, a.mu
TITLE = {"bma": "BMA", "openaq": "OpenAQ"}[org]
LH = {"bma": 8, "openaq": 16}[org]                       # Local hidden size (SC2 configuration)
H = a.horizon; SUF = "" if H == 1 else f"_h{H}"
if SC == "SC3":
    DATA, RUNS = P / f"sc3_new/data/group/sc3_m{m}{SUF}", P / f"sc3_new/sc3_new_runs_h{H}/runs/sc3_m{m}/h{H}"
else:
    DATA, RUNS = P / f"sc4_new/data/group/sc4_m{m}{SUF}", P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h{H}"
SEEDS = (7, 42, 123, 2024)
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
t0, t1 = pd.Timestamp(a.start), pd.Timestamp(a.end) + pd.Timedelta(hours=23)
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def run(st, X, Xm, te, h):
    n = PlainLSTM(X.shape[-1], h, 1, te.Y.shape[1], 0.3); n.load_state_dict(st); n.eval()
    with torch.no_grad():
        return n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean


fig, axes = plt.subplots(3, 2, figsize=(18, 14), facecolor="white")
checks, rows = [], []
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    tr = WindowedDataset(DATA / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(DATA / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    pf, pl = [], []
    for s in SEEDS:
        R = RUNS / f"fl_s{s}_mu{mu}"
        Pr = run(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu"), X, Xm, te, 16)
        S = pd.read_csv(R / "per_location_fedavg_summary.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        pf.append(Pr[:, -1])
        L = RUNS / f"local_s{s}_{org}"
        Pr = run(torch.load(L / f"{org}_local_models" / f"{slug}.pt", map_location="cpu", weights_only=False), X, Xm, te, LH)
        S = pd.read_csv(L / f"{org}_local_per_district_mae.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[S.district == slug].test_mae.iloc[0])))
        pl.append(Pr[:, -1])
    tt = pd.to_datetime(np.load(DATA / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)   # time of the H-ahead value
    d = pd.DataFrame({"time": tt, "observed": np.where(MSK[:, -1], OBS[:, -1], np.nan), "fedprox": np.mean(pf, 0),
                      "local": np.mean(pl, 0)})
    d = d[(d.time >= t0) & (d.time <= t1)].copy(); d["group"] = grp; rows.append(d)
    mf, ml = (d.fedprox - d.observed).abs().mean(), (d.local - d.observed).abs().mean()
    ax = axes[gi // 2, gi % 2]
    ax.plot(d.time, d.observed, color="black", lw=2.0, label="Observed")
    ax.plot(d.time, d.fedprox, color="#2E75B6", lw=1.7, ls="--", label=f"FedProx ($\\mu$ = {mu})")
    ax.plot(d.time, d.local, color="#D93025", lw=1.7, ls=":", label="Local")
    ax.set_title(f"{TITLE}, {grp}: MAE FedProx {mf:.2f}, Local {ml:.2f} $\\mu$g/m$^3$", fontsize=15, fontweight="bold")
    ax.set_ylim(0, np.nanmax(d[["observed", "fedprox", "local"]].values) * 1.2)
    ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=14); ax.tick_params(labelsize=13); ax.grid(alpha=0.25)
    ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper right", fontsize=12, frameon=False, ncol=3)
    print(f"{grp:18s}: {a.start}..{a.end} MAE FedProx {mf:.3f} Local {ml:.3f} ({'Local' if ml < mf else 'FedProx'} lower)")
fig.suptitle(f"{SC}, {TITLE}, {H}-hour horizon, m = 1, {t0:%d %b}–{pd.Timestamp(a.end):%d %b %Y}: observed vs FedProx vs Local "
             "(forecast = mean over 4 seeds)", fontsize=17, fontweight="bold", y=0.995)
fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=1.5)
print(f"check: reproduced vs saved whole-test MAE, max |diff| over {len(checks)} runs = {max(checks):.2e}")
assert max(checks) < 1e-3
OUT = P / "sc3_sc4_new_compare" / f"window_fl_vs_local_h{H}_{SC}_{org}_m{m}_{t0:%m%d}-{pd.Timestamp(a.end):%m%d}"
pd.concat(rows).round(3).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=200, facecolor="white")      # PNG only
print("saved ->", f"{OUT}.png/.csv")
