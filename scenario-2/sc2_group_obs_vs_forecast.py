"""SC2: observed vs forecasted PM2.5 averaged over the zones of each district group, BMA and OpenAQ, FedProx (mu = 0.1),
same design as the SC3 / SC4 group figures. NO training: the saved FL models are run on the fixed test windows.
  1 h : scenario-2/config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu0.1/models.pt
        (per zone), train stats scenario-2/windowed_stuck12/, test scenario-2/sc2_fixed_test/windowed/ (as sc2_eval_fixed_test.py)
        check vs sc2_fixed_test/eval_per_zone_seed.csv (new_mse; only MSE is saved for 1 h)
  6/24: scenario-2/sc2_fixed_test/horizons/h{H}/fl_s{s}_mu0.1/{org}_weights/{zone}/round_50.pt,
        windows scenario-2/sc2_fixed_test/windowed_h{H}/ ; check vs per_location_fedavg_summary.csv (test_mae)
Model h16, dropout 0.3. Zone indices: scenario-2/matched_stuck12/matched_stations.csv. Forecast = mean over 4 seeds;
group series = mean over the group's zones with an observed target; at 6 / 24 h the value H hours ahead is plotted.

    cd <project> && python3 -u scenario-2/sc2_group_obs_vs_forecast.py --horizon 1 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_group_obs_vs_forecast_h1.log
-> scenario-2/sc2_fixed_test/plots/sc2_group_obs_vs_forecast_h{H}.{png,csv}
"""
import argparse, glob, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scenario-2")
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

_p = argparse.ArgumentParser(); _p.add_argument("--horizon", type=int, default=1, choices=(1, 6, 24))
H = _p.parse_args().horizon
F = Path("scenario-2/sc2_fixed_test")
OUT = str(F / "plots" / f"sc2_group_obs_vs_forecast_h{H}")
SEEDS = (7, 42, 123, 2024)
HOURS = 168
M = pd.read_csv("scenario-2/matched_stuck12/matched_stations.csv").set_index("station")
G = pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone").group
GROUPS = ["Central Bangkok", "Southern Bangkok", "Northern Bangkok", "Eastern Bangkok", "Northern Thonburi",
          "Southern Thonburi"]
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
if H == 1:
    E1 = pd.read_csv(F / "eval_per_zone_seed.csv")
    STATE = {s: torch.load(glob.glob(f"scenario-2/config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu0.1")[0]
                           + "/models.pt", map_location="cpu", weights_only=False) for s in SEEDS}
TRW, TEW = (Path("scenario-2/windowed_stuck12"), F / "windowed") if H == 1 else (F / f"windowed_h{H}", F / f"windowed_h{H}")
rows, series = [], {}
for org in ("bma", "openaq"):
    for z in G.index:
        i = int(M.loc[z, f"{org}_index"])
        tr = WindowedDataset(TRW / f"{org}_train.npz", station_indices=[i])
        te = WindowedDataset(TEW / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[i])
        X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
        OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
        preds = []
        for s in SEEDS:
            m = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
            st = STATE[s][org][z] if H == 1 else torch.load(F / f"horizons/h{H}/fl_s{s}_mu0.1/{org}_weights/{z}/round_50.pt",
                                                            map_location="cpu")
            m.load_state_dict(st); m.eval()
            with torch.no_grad():
                P = m(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
            e = (P - OBS)[MSK]
            if H == 1:
                ref = float(E1[(E1.org == org) & (E1.method == "FedProx mu=0.1") & (E1.seed == s) & (E1.zone == z)].new_mse.iloc[0])
                rows.append({"org": org, "zone": z, "seed": s, "metric": "mse", "reproduced": float(np.mean(e ** 2)), "saved": ref})
            else:
                d = pd.read_csv(F / f"horizons/h{H}/fl_s{s}_mu0.1/per_location_fedavg_summary.csv")
                ref = float(d[(d.org == org) & (d.location == z)].test_mae.iloc[0])
                rows.append({"org": org, "zone": z, "seed": s, "metric": "mae", "reproduced": float(np.abs(e).mean()), "saved": ref})
            preds.append(P[:, -1])
        series[(org, z)] = (OBS[:, -1], MSK[:, -1], np.mean(preds, 0))
C = pd.DataFrame(rows); C["diff"] = (C.reproduced - C.saved).abs()
print(f"check: reproduced vs saved test {C.metric.iloc[0].upper()}, max |diff| over {len(C)} zone-client-seed runs = {C['diff'].max():.2e}")
C.sort_values("diff").to_csv(f"{OUT}_check.csv", index=False)
assert C["diff"].max() < 1e-3

out = []
fig, axes = plt.subplots(len(GROUPS), 2, figsize=(13, 2.55 * len(GROUPS)), facecolor="white")
for gi, g in enumerate(GROUPS):
    zs = list(G.index[G == g])
    for ci, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        O = np.stack([series[(org, z)][0] for z in zs]); K = np.stack([series[(org, z)][1] for z in zs])
        P = np.stack([series[(org, z)][2] for z in zs]); cnt = K.sum(0)
        o = np.where(cnt > 0, (O * K).sum(0) / np.maximum(cnt, 1), np.nan)
        f = np.where(cnt > 0, (P * K).sum(0) / np.maximum(cnt, 1), np.nan)
        mae = np.nanmean(np.abs(o - f))     # group-mean series, H hours ahead, whole test period
        ax = axes[gi, ci]; t = np.arange(HOURS)
        ax.plot(t, o[:HOURS], color="black", lw=1.6, label="Observed")
        ax.plot(t, f[:HOURS], color="#e8822d", lw=1.6, ls="--", label="Forecasted")
        ax.set_title(f"{title}, {g} (MAE={mae:.2f} " + r"$\mu$g/m$^3$)", fontsize=11, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[:HOURS], f[:HOURS]]) * 1.25)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=10)
        if gi == len(GROUPS) - 1:
            ax.set_xlabel("Test time index (hours)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        print(f"{title:6s} {g:18s}: group-mean MAE over the whole test period {mae:.3f} ({len(zs)} zones)")
        out.append({"client": title, "group": g, "zones": len(zs), "group_mean_mae_test": round(mae, 4)})
fig.tight_layout(h_pad=1.2)
pd.DataFrame(out).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=250, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
