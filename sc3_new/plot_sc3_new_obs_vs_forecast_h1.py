"""SC3 new (GROUP level), 1 h: observed vs forecasted group-average PM2.5 for all 6 district groups (rows), BMA and
OpenAQ (columns), at the setting chosen from the 1 h group-win counts: BMA m = 4, OpenAQ m = 5, both FedProx
mu = 0.01. Test MAE (whole test period, mean over 4 seeds) in each title. NO training: the saved round_50.pt weights
of the 4 seeds are run on the test windows; forecast = mean over seeds; first 168 test hours shown. Check: each seed's
reproduced test MAE equals the saved per_location_fedavg_summary.csv value.
--bma_data / --openaq_data: the group input windows (default data/group; any identical copy).

    cd sc3_new && python3 -u plot_sc3_new_obs_vs_forecast_h1.py 2>&1 | tee plots/obs_vs_forecast/sc3_new_obs_vs_forecast_h1.log
-> plots/obs_vs_forecast/sc3_new_obs_vs_forecast_h1_chosen.png
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

_p = argparse.ArgumentParser()
_p.add_argument("--bma_data", default=str(HERE / "data/group"))
_p.add_argument("--openaq_data", default=str(HERE / "data/group"))
a = _p.parse_args()
DATA = {"bma": Path(a.bma_data), "openaq": Path(a.openaq_data)}
CHOSEN = {"bma": (4, "0.01"), "openaq": (5, "0.01")}                 # (m, mu)
RUNS = HERE / "sc3_new_runs_h1" / "runs"
RES = pd.read_csv(HERE / "sc3_new_runs_h1" / "results_sc3_new.csv")
OUT = HERE / "plots" / "obs_vs_forecast"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS, HOURS = (7, 42, 123, 2024), 168
ST = pd.read_csv(HERE / "data/group/prepared/bma_stations.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

fig, axes = plt.subplots(6, 2, figsize=(16, 21), facecolor="white")
checks = []
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        m, mu = CHOSEN[org]
        W = DATA[org] / f"sc3_m{m}"
        tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
        te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
        X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
        OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
        preds = []
        for s in SEEDS:
            R = RUNS / f"sc3_m{m}" / "h1" / f"fl_s{s}_mu{mu}"
            net = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
            net.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); net.eval()
            with torch.no_grad():
                P = net(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
            S = pd.read_csv(R / "per_location_fedavg_summary.csv")
            checks.append(abs(float(np.abs(P - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
            preds.append(P[:, -1])
        f = np.mean(preds, 0); o = np.where(MSK[:, -1], OBS[:, -1], np.nan)
        mae = RES[(RES.group == grp) & (RES.client == org) & (RES.m == m) & (RES.method == f"FedProx {mu}")].test_mae.iloc[0]
        tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"])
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
        print(f"{grp:18s} {title:6s}: m = {m}, FedProx {mu}, test MAE {mae:.3f}", flush=True)
fig.suptitle("SC3 (group level), 1-hour horizon: observed vs forecasted group-average PM$_{2.5}$ "
             "(BMA m = 4, OpenAQ m = 5, FedProx $\\mu$ = 0.01, mean over 4 seeds)", fontsize=15, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.3)
fig.savefig(OUT / "sc3_new_obs_vs_forecast_h1_chosen.png", dpi=220, facecolor="white")      # PNG only
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", OUT / "sc3_new_obs_vs_forecast_h1_chosen.png")
