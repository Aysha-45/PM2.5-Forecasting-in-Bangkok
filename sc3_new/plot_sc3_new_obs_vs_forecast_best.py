"""SC3 new (GROUP level): observed vs forecasted group-average PM2.5 for all 6 district groups (rows), BMA and OpenAQ
(columns), at one horizon. Each panel uses that group's BEST FL setting AND best m by test MAE (mean over 4 seeds,
whole test period). NO training: the saved round_50.pt weights of the 4 seeds are run on the test windows,
forecast = mean over seeds; at 6 h / 24 h the value H hours ahead (last step) is plotted; first 168 test hours.
Check: each seed's reproduced test MAE equals the saved per_location_fedavg_summary.csv value.
--data: the group input windows (default data/group; any identical copy).

    cd sc3_new && python3 -u plot_sc3_new_obs_vs_forecast_best.py --horizon 6 2>&1 | tee plots/obs_vs_forecast/sc3_new_obs_vs_forecast_h6_best.log
-> plots/obs_vs_forecast/sc3_new_obs_vs_forecast_h{H}_best.{png,csv}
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
_p.add_argument("--horizon", type=int, default=6, choices=(1, 6, 24))
_p.add_argument("--data", default=str(HERE / "data/group"))
a = _p.parse_args()
H, DATA = a.horizon, Path(a.data)
RD = HERE / f"sc3_new_runs_h{H}"
RES = pd.read_csv(RD / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
RES = RES[RES.horizon_h == H]
FL = {"FedAvg": "0", "FedProx 0.01": "0.01", "FedProx 0.1": "0.1", "FedProx 1.0": "1.0"}
OUT = HERE / "plots" / "obs_vs_forecast"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS, HOURS = (7, 42, 123, 2024), 168
ST = pd.read_csv(HERE / "data/group/prepared/bma_stations.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

fig, axes = plt.subplots(6, 2, figsize=(16, 21), facecolor="white")
checks, rows = [], []
sfx = "" if H == 1 else f"_h{H}"
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        t = RES[(RES.group == grp) & (RES.client == org)]
        f_ = t[t.method.isin(FL)]; r = f_.loc[f_.test_mae.idxmin()]
        meth, m, mae = r.method, int(r.m), r.test_mae
        lmae = t[(t.method == "Local") & (t.m == m)].test_mae.iloc[0]
        W = DATA / f"sc3_m{m}{sfx}"
        tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
        te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
        X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
        OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
        preds = []
        for s in SEEDS:
            R = RD / "runs" / f"sc3_m{m}" / f"h{H}" / f"fl_s{s}_mu{FL[meth]}"
            net = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
            net.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); net.eval()
            with torch.no_grad():
                P = net(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
            S = pd.read_csv(R / "per_location_fedavg_summary.csv")
            checks.append(abs(float(np.abs(P - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
            preds.append(P[:, -1])
        f = np.mean(preds, 0); o = np.where(MSK[:, -1], OBS[:, -1], np.nan)
        tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
        ax = axes[gi, j]
        ax.plot(tt[:HOURS], o[:HOURS], color="black", lw=1.7, label="Observed")
        ax.plot(tt[:HOURS], f[:HOURS], color="#e8822d", lw=1.7, ls="--", label="Forecasted")
        ml = meth.replace("FedProx ", "FedProx $\\mu$=")
        ax.set_title(f"{title}, {grp}, {ml}, m = {m}\ntest MAE = {mae:.2f} $\\mu$g/m$^3$", fontsize=13, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[:HOURS], f[:HOURS]]) * 1.3)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=11)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        if gi == 5:
            ax.set_xlabel("Date (2026)", fontsize=12)
        ax.legend(loc="upper right", fontsize=11, frameon=False, ncol=2)
        rows.append({"group": grp, "client": title, "fl_method": meth, "m": m, "fl_test_mae": round(mae, 4),
                     "local_test_mae_same_m": round(lmae, 4)})
        print(f"{grp:18s} {title:6s}: {meth}, m = {m}, FL MAE {mae:.3f} (Local {lmae:.3f})", flush=True)
fig.suptitle(f"SC3 (group level), {H}-hour horizon: observed vs forecasted group-average PM$_{{2.5}}$ "
             f"(best FL setting and m per group by MAE, mean over 4 seeds)", fontsize=15, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.3)
fig.savefig(OUT / f"sc3_new_obs_vs_forecast_h{H}_best.png", dpi=220, facecolor="white")      # PNG only
pd.DataFrame(rows).to_csv(OUT / f"sc3_new_obs_vs_forecast_h{H}_best.csv", index=False)
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", OUT / f"sc3_new_obs_vs_forecast_h{H}_best.png")
