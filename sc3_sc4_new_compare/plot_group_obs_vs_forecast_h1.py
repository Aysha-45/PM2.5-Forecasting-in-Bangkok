"""SC3 / SC4 (group level), 1 h: observed vs forecasted group-average PM2.5 for all 6 district groups (rows), BMA and
OpenAQ (columns), at the FIXED setting: FedProx mu = 0.1 (from the SC2 1 h tuning), m = 1 (one partner group: most
correlated in SC3, nearest in SC4). Title MAE = test MAE over the whole test period and all forecast hours, mean over
4 seeds (results CSV, same as the tables). NO training: the saved round_50.pt weights of the 4 seeds are run on the
test windows; forecast = mean over seeds; first 168 test hours shown. Check: each seed's reproduced test MAE equals the
saved per_location_fedavg_summary.csv value. Model loading as sc3_new/plot_sc3_new_obs_vs_forecast_h1.py.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_group_obs_vs_forecast_h1.py --scenario SC3 \
        2>&1 | tee sc3_sc4_new_compare/obs_vs_forecast_h1_SC3_mu0.1_m1.log
-> sc3_sc4_new_compare/obs_vs_forecast_h1_{scenario}_mu{mu}_m{m}.png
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
_p.add_argument("--m", type=int, default=1, choices=range(1, 6))
_p.add_argument("--mu", default="0.1")
a = _p.parse_args()
SC, m, mu = a.scenario, a.m, a.mu
if SC == "SC3":
    DATA, RUNS = P / f"sc3_new/data/group/sc3_m{m}", P / f"sc3_new/sc3_new_runs_h1/runs/sc3_m{m}/h1"
    RES = pd.read_csv(P / "sc3_new/sc3_new_runs_h1/results_sc3_new.csv").query("horizon_h == 1")
else:
    DATA, RUNS = P / f"sc4_new/data/group/sc4_m{m}", P / f"sc4_new/sc4_new_final/runs/sc4_m{m}/h1"
    RES = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv").query("horizon_h == 1")
SEEDS, HOURS = (7, 42, 123, 2024), 168
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
PART = "most correlated group" if SC == "SC3" else "nearest group"
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

fig, axes = plt.subplots(6, 2, figsize=(16, 21), facecolor="white")
checks = []
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        tr = WindowedDataset(DATA / f"{org}_train.npz", station_indices=[gi])
        te = WindowedDataset(DATA / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
        X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
        OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
        preds = []
        for s in SEEDS:
            R = RUNS / f"fl_s{s}_mu{mu}"
            net = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
            net.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); net.eval()
            with torch.no_grad():
                Pr = net(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
            S = pd.read_csv(R / "per_location_fedavg_summary.csv")
            checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
            preds.append(Pr[:, -1])
        f = np.mean(preds, 0); o = np.where(MSK[:, -1], OBS[:, -1], np.nan)
        mae = float(RES[(RES.group == grp) & (RES.client == org) & (RES.m == m) & (RES.method == f"FedProx {mu}")].test_mae.iloc[0])
        tt = pd.to_datetime(np.load(DATA / f"{org}_test.npz")["target_time"])
        ax = axes[gi, j]
        ax.plot(tt[:HOURS], o[:HOURS], color="black", lw=1.7, label="Observed")
        ax.plot(tt[:HOURS], f[:HOURS], color="#e8822d", lw=1.7, ls="--", label="Forecasted")
        ax.set_title(f"{title}, {grp}, FedProx $\\mu$={mu}, m = {m}\ntest MAE = {mae:.2f} $\\mu$g/m$^3$", fontsize=13,
                     fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[:HOURS], f[:HOURS]]) * 1.3)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=11)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        if gi == 5:
            ax.set_xlabel("Date (2026)", fontsize=12)
        ax.legend(loc="upper right", fontsize=11, frameon=False, ncol=2)
        print(f"{SC} {grp:18s} {title:6s}: m = {m}, FedProx {mu}, test MAE {mae:.3f}", flush=True)
fig.suptitle(f"{SC} (group level), 1-hour horizon: observed vs forecasted group-average PM$_{{2.5}}$ "
             f"(FedProx $\\mu$ = {mu}, m = {m}: {PART}; forecast = mean over 4 seeds)", fontsize=15, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.3)
OUT = P / "sc3_sc4_new_compare" / f"obs_vs_forecast_h1_{SC}_mu{mu}_m{m}.png"
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
fig.savefig(OUT, dpi=220, facecolor="white")      # PNG only
print("saved ->", OUT)
