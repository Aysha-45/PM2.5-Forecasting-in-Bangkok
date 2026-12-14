"""SC1 (city-wide series): observed vs forecasted PM2.5 at 1 h / 6 h / 24 h, BMA and OpenAQ, FedProx (mu = 0.1), same
style as the SC3 / SC4 group figures. NO training: the saved final FL models are run on the fixed test windows.
  1 h : scenario-1/runs/h32_b32/final_fl_r50le2_s{s}_h32_b32_d0.1_adam_lr0.001_mu0.1/{org}_cityavg_fedavg_model.pt,
        train stats windowed_cityavg/, test sc1_fixed_test/windowed_cityavg/   (as sc1_eval_fixed_test.py)
  6/24: scenario-1/runs/h32b32_lr0.001_dr0.1_h{H}/fl/s{s}_mu0.1/{org}_cityavg_fedavg_model.pt,
        train stats windowed_cityavg_h{H}/, test sc1_fixed_test/windowed_cityavg_h{H}/   (as sc1_eval_fixed_horizon.py)
Model h32, dropout 0.1. Forecast = mean over the 4 seeds; at 6 / 24 h the value H hours ahead (last step) is plotted.
Check: reproduced test MAE (all steps) vs sc1_fixed_test/table_metrics_per_seed.csv (1 h) and eval_h{H}_per_seed.csv.

    cd <project> && python3 -u scenario-1/sc1_obs_vs_forecast_horizons.py 2>&1 | tee scenario-1/plots_paper/sc1_obs_vs_forecast_horizons.log
-> scenario-1/plots_paper/sc1_obs_vs_forecast_horizons.{png,csv}
"""
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path.insert(0, "scenario-2")
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

OUT = "scenario-1/plots_paper/sc1_obs_vs_forecast_horizons_fixedmu"
SEEDS = ("7", "42", "123", "2024")
HOURS = 168
_p = argparse.ArgumentParser()
_p.add_argument("--start", default="", help="plot window start, e.g. 2026-01-14; default = first 168 test hours")
_p.add_argument("--end", default="2026-01-18")
A = _p.parse_args()
if A.start:
    OUT += f"_{pd.Timestamp(A.start):%m%d}-{pd.Timestamp(A.end):%m%d}"
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
MU = {1: "0", 6: "0", 24: "0"}   # fixed: FedAvg (mu = 0) at every horizon, tuned at 1 h
LAB = {"0": "FedAvg", "0.1": r"FedProx $\mu$=0.1", "1.0": r"FedProx $\mu$=1.0"}
T1 = pd.read_csv("sc1_fixed_test/table_metrics_per_seed.csv", dtype={"mu": str})
TAB = pd.read_csv("thesis/final_results_table.csv")   # Table 3 values; the title MAE is taken from here


def table_mae(H, org):
    meth = "FedAvg" if MU[H] == "0" else f"FedProx {MU[H]}"
    return float(TAB[(TAB.scenario == "SC1") & (TAB.horizon_h == H) & (TAB.client == org) & (TAB.method == meth)].mae.iloc[0])


def paths(H, s, org):
    if H == 1:
        return (Path("windowed_cityavg"), Path("sc1_fixed_test/windowed_cityavg"),
                Path(f"scenario-1/runs/h32_b32/final_fl_r50le2_s{s}_h32_b32_d0.1_adam_lr0.001_mu{MU[H]}/{org}_cityavg_fedavg_model.pt"))
    return (Path(f"windowed_cityavg_h{H}"), Path(f"sc1_fixed_test/windowed_cityavg_h{H}"),
            Path(f"scenario-1/runs/h32b32_lr0.001_dr0.1_h{H}/fl/s{s}_mu{MU[H]}/{org}_cityavg_fedavg_model.pt"))


def saved_mae(H, org, s):
    if H == 1:
        r = T1[(T1.method == ("FedAvg" if MU[H] == "0" else "FedProx")) & (T1.mu == MU[H]) & (T1.org == org) & (T1.seed == int(s))]
        return float(r.mae.iloc[0])
    E = pd.read_csv(f"sc1_fixed_test/eval_h{H}_per_seed.csv")
    return float(E[(E.method == ("FedAvg mu=0" if MU[H] == "0" else f"FedProx mu={MU[H]}")) & (E.org == org) & (E.seed == int(s))].new_mae.iloc[0])


rows, res = [], {}
for H in (1, 6, 24):
    for org in ("bma", "openaq"):
        preds = []
        for s in SEEDS:
            trd, ted, mp = paths(H, s, org)
            tr = WindowedDataset(trd / f"{org}_train.npz")
            te = WindowedDataset(ted / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std)
            m = PlainLSTM(tr.X.shape[-1], 32, 1, tr.Y.shape[1], 0.1)
            m.load_state_dict(torch.load(mp, map_location="cpu")); m.eval()
            with torch.no_grad():
                P = m(torch.from_numpy(te.X), torch.from_numpy(te.X_mask)).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
            OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
            mae = np.abs(P - OBS)[MSK].mean(); ref = saved_mae(H, org, s)
            rows.append({"h": H, "org": org, "seed": s, "mae_reproduced": mae, "mae_saved": ref})
            preds.append(P[:, -1])
        res[(H, org)] = (OBS[:, -1], MSK[:, -1], np.mean(preds, 0),
                         pd.to_datetime(np.load(ted / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1))
C = pd.DataFrame(rows); d = (C.mae_reproduced - C.mae_saved).abs().max()
print(f"check: reproduced vs saved test MAE, max |diff| over 24 runs = {d:.2e}"); assert d < 1e-3, C

out = []
fig, axes = plt.subplots(3, 2, figsize=(16, 11), facecolor="white")
for i, H in enumerate((1, 6, 24)):
    for j, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        o, k, f, tt = res[(H, org)]
        o = np.where(k, o, np.nan); mae = np.nanmean(np.abs(o - f)); tab = table_mae(H, org)
        W = ((tt >= pd.Timestamp(A.start)) & (tt <= pd.Timestamp(A.end) + pd.Timedelta(hours=23))) if A.start else (np.arange(len(tt)) < HOURS)
        ax = axes[i, j]; t = tt[W]
        ax.plot(t, o[W], color="black", lw=1.6, label="Observed")
        ax.plot(t, f[W], color="#e8822d", lw=1.6, ls="--", label="Forecasted")
        ax.set_title(f"{title}, {H}-hour horizon, {LAB[MU[H]]}, test MAE = {tab:.2f} " + r"$\mu$g/m$^3$", fontsize=15, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[W], f[W]]) * 1.4)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=15); ax.tick_params(labelsize=15)
        if i == 2:
            ax.set_xlabel("Date (2026)", fontsize=15)
        ax.legend(loc="upper left", fontsize=15, frameon=False)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        print(f"{title} {H} h plotted {t[0]} -> {t[-1]}")
        print(f"{title:6s} {H:>2d} h: title MAE (Table 3) {tab:.3f}; plotted-curve MAE (H hours ahead, seed-mean) {mae:.3f}")
        out.append({"client": title, "horizon_h": H, "mae_table3_in_title": round(tab, 4), "mae_plotted_curve": round(mae, 4)})
fig.tight_layout(h_pad=1.2)
pd.DataFrame(out).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=250, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
