"""SC4 new (GROUP level): observed vs forecasted group-average PM2.5, one figure per district group (6 figures).
Rows = 1 h / 6 h / 24 h, columns = BMA / OpenAQ. Each panel uses that group's BEST m by test MAE (mean over 4 seeds, all
forecast steps, from the results CSV) with the best FL setting of the horizon (FedProx mu 0.01 at 1 h and 6 h, mu 0.1 at
24 h). Observed vs FL forecast only (no Local line); FL MAE and MSE in the panel title. The Local models are
still re-run for the check only. NO training: the saved final weights (FL round_50.pt, Local final model) of the 4 seeds are run on the
test windows and the forecast is the mean over the seeds; at 6 h / 24 h the value H hours ahead (last step) is plotted,
first 168 test hours. Check: each seed's reproduced test MAE (all steps) must equal the saved result (FL
per_location_fedavg_summary.csv, Local {org}_local_per_district_mae.csv).
--data: the group input windows (default data/group; any identical copy).

    cd sc4_new && python3 -u plot_sc4_new_group_obs_vs_forecast.py 2>&1 | tee plots/obs_vs_forecast/sc4_new_obs_vs_forecast.log
-> plots/obs_vs_forecast/sc4_new_{group}_obs_vs_forecast_best_m.png (6 files), sc4_new_obs_vs_forecast_choices.csv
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

_p = argparse.ArgumentParser(); _p.add_argument("--data", default=str(HERE / "data/group"))
DATA = Path(_p.parse_args().data)
RUNS = HERE / "sc4_new_final" / "runs"
RES = pd.read_csv(HERE / "sc4_new_final" / "results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
OUT = HERE / "plots" / "obs_vs_forecast"; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (7, 42, 123, 2024)
FLB = {1: "0.01", 6: "0.01", 24: "0.1"}
LOCAL_H = {"bma": 8, "openaq": 16}                     # Local hidden size (SC2 configuration)
HOURS = 168
ST = pd.read_csv(HERE / "data/group/prepared/bma_stations.csv")             # slug, group, n_zones (order = data axis)
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})


def run(sd, X, Xm, te, hid):
    net = PlainLSTM(X.shape[-1], hid, 1, te.Y.shape[1], 0.3); net.load_state_dict(sd); net.eval()
    with torch.no_grad():
        return net(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean


choices, checks = [], []
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    fig, axes = plt.subplots(3, 2, figsize=(16, 11.5), facecolor="white")
    for i, H in enumerate((1, 6, 24)):
        sfx = "" if H == 1 else f"_h{H}"
        for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
            meth = f"FedProx {FLB[H]}"
            t = RES[(RES.group == grp) & (RES.horizon_h == H) & (RES.client == org)]
            tf = t[t.method == meth].set_index("m"); m = int(tf.test_mae.idxmin())
            mae, mse = tf.test_mae[m], tf.test_mse[m]
            lmae = t[(t.method == "Local") & (t.m == m)].test_mae.iloc[0]
            W = DATA / f"sc4_m{m}{sfx}"
            tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
            te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
            X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
            OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
            pf, pl = [], []
            for s in SEEDS:
                R = RUNS / f"sc4_m{m}" / f"h{H}" / f"fl_s{s}_mu{FLB[H]}"
                P = run(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu"), X, Xm, te, 16)
                S = pd.read_csv(R / "per_location_fedavg_summary.csv")
                checks.append(abs(float(np.abs(P - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
                pf.append(P[:, -1])
                L = RUNS / f"sc4_m{m}" / f"h{H}" / f"local_s{s}_{org}"
                P = run(torch.load(L / f"{org}_local_models" / f"{slug}.pt", map_location="cpu", weights_only=False), X, Xm, te, LOCAL_H[org])
                S = pd.read_csv(L / f"{org}_local_per_district_mae.csv")
                checks.append(abs(float(np.abs(P - OBS)[MSK].mean()) - float(S[S.district == slug].test_mae.iloc[0])))
                pl.append(P[:, -1])
            f, l = np.mean(pf, 0), np.mean(pl, 0); o = np.where(MSK[:, -1], OBS[:, -1], np.nan)
            tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
            ax = axes[i, j]
            ax.plot(tt[:HOURS], o[:HOURS], color="black", lw=1.8, label="Observed")
            ax.plot(tt[:HOURS], f[:HOURS], color="#e8822d", lw=1.7, ls="--", label="Forecasted")      # no Local line
            ax.set_title(f"{title}, {H}-hour horizon, FedProx $\\mu$={FLB[H]}, best m = {m}\n"
                         f"test MAE = {mae:.2f} $\\mu$g/m$^3$ (best m by MAE)", fontsize=13, fontweight="bold")
            ax.set_ylim(0, np.nanmax(np.r_[o[:HOURS], f[:HOURS]]) * 1.3)
            ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=13); ax.tick_params(labelsize=12)
            ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
            if i == 2:
                ax.set_xlabel("Date (2026)", fontsize=13)
            ax.legend(loc="upper right", fontsize=12, frameon=False, ncol=2)
            choices.append({"group": grp, "horizon_h": H, "client": title, "fl_method": meth, "best_m_by_mae": m,
                            "fl_test_mae": round(mae, 4), "fl_test_mse": round(mse, 4), "local_test_mae_same_m": round(lmae, 4)})
            print(f"{grp:18s} {H:>2d} h {title:6s}: best m = {m}  FL MAE {mae:.3f} | Local MAE {lmae:.3f}", flush=True)
    fig.suptitle(f"SC4 (group level), {grp}: observed vs forecasted group-average PM$_{{2.5}}$ "
                 f"(best m by MAE, mean over 4 seeds)", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975), h_pad=1.4)
    fig.savefig(OUT / f"sc4_new_{slug}_obs_vs_forecast_best_m.png", dpi=250, facecolor="white")     # PNG only
    plt.close(fig)
pd.DataFrame(choices).to_csv(OUT / "sc4_new_obs_vs_forecast_choices.csv", index=False)
print(f"check: reproduced vs saved test MAE (FL + Local), max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", OUT)
