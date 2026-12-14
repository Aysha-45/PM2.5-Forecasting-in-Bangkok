"""SC2 1-hour-ahead: observed vs forecasted PM2.5, mean over all 50 zones, BMA and OpenAQ, FedProx mu = 0.01; same style
as the SC1 1 h figure (two panels, first 168 test hours, "Test time index (hours)"). NO training: saved FL weights only
(as the 1 h row of sc2_obs_vs_forecast_horizons.py). Title MAE = Table 3 value (thesis/final_results_table.csv).

    cd <project> && python3 -u scenario-2/sc2_obs_vs_forecast_1h.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_obs_vs_forecast_1h.log
-> scenario-2/sc2_fixed_test/plots/sc2_obs_vs_forecast_1h.{png,csv}
"""
import glob, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scenario-2")
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

F = Path("scenario-2/sc2_fixed_test")
OUT = str(F / "plots" / "sc2_obs_vs_forecast_1h")
SEEDS = (7, 42, 123, 2024)
HOURS = 168
MU = "0.01"
M = pd.read_csv("scenario-2/matched_stuck12/matched_stations.csv").set_index("station")
ZONES = list(pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").zone)
TAB = pd.read_csv("thesis/final_results_table.csv")
E1 = pd.read_csv(F / "eval_per_zone_seed.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
STATE = {s: torch.load(glob.glob(f"scenario-2/config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu{MU}")[0]
                       + "/models.pt", map_location="cpu", weights_only=False) for s in SEEDS}

rows, out = [], []
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.25), facecolor="white")
for ax, (org, title) in zip(axes, [("bma", "BMA"), ("openaq", "OpenAQ")]):
    O, K, P = [], [], []
    for z in ZONES:
        i = int(M.loc[z, f"{org}_index"])
        tr = WindowedDataset(Path("scenario-2/windowed_stuck12") / f"{org}_train.npz", station_indices=[i])
        te = WindowedDataset(F / "windowed" / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[i])
        X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
        obs = te.Y[:, 0, 0, 0] * te.pm25_std + te.pm25_mean; msk = te.Y_mask[:, 0, 0, 0]
        preds = []
        for s in SEEDS:
            m = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3); m.load_state_dict(STATE[s][org][z]); m.eval()
            with torch.no_grad():
                p = m(X, Xm).numpy()[:, 0, 0, 0] * te.pm25_std + te.pm25_mean
            ref = float(E1[(E1.org == org) & (E1.method == f"FedProx mu={MU}") & (E1.seed == s) & (E1.zone == z)].new_mse.iloc[0])
            rows.append({"org": org, "zone": z, "seed": s, "mse_reproduced": float(np.mean((p - obs)[msk] ** 2)), "mse_saved": ref})
            preds.append(p)
        O.append(obs); K.append(msk); P.append(np.mean(preds, 0))
    O, K, P = np.stack(O), np.stack(K), np.stack(P); cnt = K.sum(0)
    o = np.where(cnt > 0, (O * K).sum(0) / np.maximum(cnt, 1), np.nan)    # 50-zone mean observed
    f = np.where(cnt > 0, (P * K).sum(0) / np.maximum(cnt, 1), np.nan)    # 50-zone mean forecast (seed mean)
    tab = float(TAB[(TAB.scenario == "SC2") & (TAB.horizon_h == 1) & (TAB.client == org) & (TAB.method == f"FedProx {MU}")].mae.iloc[0])
    t = np.arange(HOURS)
    ax.plot(t, o[:HOURS], color="black", lw=1.6, label="Observed")
    ax.plot(t, f[:HOURS], color="#e8822d", lw=1.6, ls="--", label="Forecasted")
    ax.set_title(f"{title} (MAE={tab:.2f} " + r"$\mu$g/m$^3$)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, np.nanmax(np.r_[o[:HOURS], f[:HOURS]]) * 1.25)
    ax.set_xlabel("Test time index (hours)", fontsize=10); ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=10)
    ax.legend(loc="upper right", fontsize=9, frameon=False, handlelength=1.8)
    ax.set_xticks(np.arange(0, HOURS + 8, 25)); ax.yaxis.set_major_locator(plt.MultipleLocator(20))
    mae = float(np.nanmean(np.abs(o - f)))
    print(f"{title:6s} 1 h: title MAE (Table 3) {tab:.3f}; 50-zone mean series MAE {mae:.3f}")
    out.append({"client": title, "mae_table3_in_title": round(tab, 4), "mae_50zone_mean_series": round(mae, 4)})
C = pd.DataFrame(rows); d = (C.mse_reproduced - C.mse_saved).abs().max()
print(f"check: reproduced vs saved test MSE, max |diff| over {len(C)} zone-client-seed runs = {d:.2e}"); assert d < 1e-3
fig.tight_layout()
pd.DataFrame(out).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=200, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
