"""SC2: observed vs forecasted PM2.5 averaged over ALL 50 zones (one series per client, not split by group), at the
horizons whose FL weights were saved, FedProx (mu = 0.1); same style as the SC1 figure. NO training. Model loading and
the exact-match check as in scenario-2/sc2_group_obs_vs_forecast.py. 6 h weights come from the rerun in horizons/h6_weights (same config).

    cd <project> && python3 -u scenario-2/sc2_obs_vs_forecast_horizons.py 2>&1 | tee scenario-2/sc2_fixed_test/plots/sc2_obs_vs_forecast_horizons.log
-> scenario-2/sc2_fixed_test/plots/sc2_obs_vs_forecast_horizons.{png,csv}
"""
import glob, sys, argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path.insert(0, "scenario-2")
from common_train import WindowedDataset
from model_lstm_plain import PlainLSTM

F = Path("scenario-2/sc2_fixed_test")
OUT = str(F / "plots" / "sc2_obs_vs_forecast_horizons_fixedmu")
SEEDS = (7, 42, 123, 2024)
HOURS = 168
_p = argparse.ArgumentParser()
_p.add_argument("--start", default="", help="plot window start, e.g. 2026-01-14")
_p.add_argument("--end", default="2026-01-18")
A = _p.parse_args()
if A.start:
    OUT += f"_{pd.Timestamp(A.start):%m%d}-{pd.Timestamp(A.end):%m%d}"
MU = {1: "0.1", 6: "0.1", 24: "0.1"}   # fixed: FedProx mu = 0.1 at every horizon, tuned at 1 h
HD = {6: "h6_weights", 24: "h24"}   # folders holding saved FL weights
M = pd.read_csv("scenario-2/matched_stuck12/matched_stations.csv").set_index("station")
G = pd.read_csv("scenario-1/plots_paper/station_map_zone_numbers.csv").set_index("zone").group
TAB = pd.read_csv("thesis/final_results_table.csv")   # Table 3 values; the title MAE is taken from here


def table_mae(H, org):
    return float(TAB[(TAB.scenario == "SC2") & (TAB.horizon_h == H) & (TAB.client == org) & (TAB.method == f"FedProx {MU[H]}")].mae.iloc[0])
GROUPS = ["Central Bangkok", "Southern Bangkok", "Northern Bangkok", "Eastern Bangkok", "Northern Thonburi",
          "Southern Thonburi"]
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
def series_for(H):
    global E1, STATE
    if H == 1:
        E1 = pd.read_csv(F / "eval_per_zone_seed.csv")
        STATE = {s: torch.load(glob.glob(f"scenario-2/config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu{MU[1]}")[0]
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
                st = STATE[s][org][z] if H == 1 else torch.load(F / f"horizons/{HD[H]}/fl_s{s}_mu{MU[H]}/{org}_weights/{z}/round_50.pt",
                                                                map_location="cpu")
                m.load_state_dict(st); m.eval()
                with torch.no_grad():
                    P = m(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
                e = (P - OBS)[MSK]
                if H == 1:
                    ref = float(E1[(E1.org == org) & (E1.method == f"FedProx mu={MU[1]}") & (E1.seed == s) & (E1.zone == z)].new_mse.iloc[0])
                    rows.append({"org": org, "zone": z, "seed": s, "metric": "mse", "reproduced": float(np.mean(e ** 2)), "saved": ref})
                else:
                    d = pd.read_csv(F / f"horizons/{HD[H]}/fl_s{s}_mu{MU[H]}/per_location_fedavg_summary.csv")
                    ref = float(d[(d.org == org) & (d.location == z)].test_mae.iloc[0])
                    rows.append({"org": org, "zone": z, "seed": s, "metric": "mae", "reproduced": float(np.abs(e).mean()), "saved": ref})
                preds.append(P[:, -1])
            series[(org, z)] = (OBS[:, -1], MSK[:, -1], np.mean(preds, 0))
    TT[H] = pd.to_datetime(np.load(TEW / "bma_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    C = pd.DataFrame(rows); C["diff"] = (C.reproduced - C.saved).abs()
    print(f"check: reproduced vs saved test {C.metric.iloc[0].upper()}, max |diff| over {len(C)} zone-client-seed runs = {C['diff'].max():.2e}")
    C.sort_values("diff").to_csv(f"{OUT}_check_h{H}.csv", index=False)
    assert C["diff"].max() < 1e-3

    return series

HS = (1, 6, 24)
TT = {}
S = {H: series_for(H) for H in HS}
out = []
fig, axes = plt.subplots(len(HS), 2, figsize=(13, 2.75 * len(HS)), facecolor="white", squeeze=False)
for i, H in enumerate(HS):
    for j, (org, title) in enumerate([("bma", "BMA"), ("openaq", "OpenAQ")]):
        zs = list(G.index)
        O = np.stack([S[H][(org, z)][0] for z in zs]); K = np.stack([S[H][(org, z)][1] for z in zs])
        P = np.stack([S[H][(org, z)][2] for z in zs]); cnt = K.sum(0)
        o = np.where(cnt > 0, (O * K).sum(0) / np.maximum(cnt, 1), np.nan)
        f = np.where(cnt > 0, (P * K).sum(0) / np.maximum(cnt, 1), np.nan)
        mae = np.nanmean(np.abs(o - f))     # 50-zone mean series, H hours ahead, whole test period
        tab = table_mae(H, org)             # Table 3 value (mean over zones and seeds, all forecast hours) -> title
        tt = TT[H]; W = ((tt >= pd.Timestamp(A.start)) & (tt <= pd.Timestamp(A.end) + pd.Timedelta(hours=23))) if A.start else (np.arange(len(tt)) < HOURS)
        ax = axes[i, j]; t = tt[W]
        ax.plot(t, o[W], color="black", lw=1.6, label="Observed")
        ax.plot(t, f[W], color="#e8822d", lw=1.6, ls="--", label="Forecasted")
        ax.set_title(f"{title}, {H}-hour horizon, FedProx " + r"$\mu$" + f"={MU[H]}, test MAE = {tab:.2f} " + r"$\mu$g/m$^3$", fontsize=11, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[W], f[W]]) * 1.25)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=10)
        if i == len(HS) - 1:
            ax.set_xlabel("Date (2026)", fontsize=10)
        ax.legend(loc="upper left", fontsize=9, frameon=False)
        ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        print(f"{title} {H} h plotted {t[0]} -> {t[-1]}")
        print(f"{title:6s} {H:>2d} h: title MAE (Table 3) {tab:.3f}; 50-zone mean series MAE {mae:.3f}")
        out.append({"client": title, "horizon_h": H, "mae_table3_in_title": round(tab, 4), "mae_50zone_mean_series": round(mae, 4)})
fig.tight_layout(h_pad=1.2)
pd.DataFrame(out).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=250, bbox_inches="tight", facecolor="white")   # PNG only
print("saved ->", OUT + ".png/.csv")
