"""SC3 new vs SC4 new (GROUP level) at BEST m, zoomed in.
Cases (FedProx mu 0.01 everywhere):
    1 h  BMA Northern Bangkok : SC3 m = 5 vs SC4 m = 3
    6 h  BMA Southern Bangkok : SC3 m = 1 vs SC4 m = 6  (each scenario's best m for this group; largest 6 h gap)
ONE common window for all cases: the HOURS-long window with the largest mean normalised |SC3 - SC4|
(each case's |gap| divided by its whole-test mean, then averaged over cases) (top: observed + both forecasts; bottom strip:
SC3 - SC4 forecast). NO training: saved round_50.pt weights of the 4 seeds, forecast = mean over seeds.
Check: each seed's reproduced test MAE equals the saved per_location_fedavg_summary.csv value.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_bestm_zoom.py --sc3_data D3 --sc4_data D4 \
        2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_bestm_zoom.log
-> sc3_sc4_new_compare/sc3_vs_sc4_bestm_zoom.{png,csv}
"""
import argparse, sys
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
_p.add_argument("--hours", type=int, default=72)
a = _p.parse_args()
MU, SEEDS, HOURS = "0.01", (7, 42, 123, 2024), a.hours
CASES = [(1, "bma", "Northern Bangkok", 5, 3), (6, "bma", "Southern Bangkok", 1, 6)]   # (H, org, group, m SC3, m SC4)
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
checks, rows = [], []


def forecast(sc, H, org, gi, slug, m):
    p = sc.lower(); sfx = "" if H == 1 else f"_h{H}"
    W = Path(a.sc3_data if sc == "SC3" else a.sc4_data) / f"{p}_m{m}{sfx}"
    RUNS = P / f"sc3_new/sc3_new_runs_h{H}/runs" if sc == "SC3" else P / "sc4_new/sc4_new_final/runs"
    tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    out = []
    for s in SEEDS:
        R = RUNS / f"{p}_m{m}" / f"h{H}" / f"fl_s{s}_mu{MU}"
        n = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
        n.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); n.eval()
        with torch.no_grad():
            Pr = n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
        S = pd.read_csv(R / "per_location_fedavg_summary.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        out.append(Pr[:, -1])
    tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    return np.mean(out, 0), np.where(MSK[:, -1], OBS[:, -1], np.nan), tt


FC = {}
for k, (H, org, grp, m3, m4) in enumerate(CASES):
    gi = int(np.where(ST.group == grp)[0][0]); slug = ST.station[gi]
    f3, o, tt = forecast("SC3", H, org, gi, slug, m3); f4, _, _ = forecast("SC4", H, org, gi, slug, m4)
    FC[k] = (f3, f4, o, tt)
G = [pd.Series(np.abs(v[0] - v[1]) / np.abs(v[0] - v[1]).mean(), index=v[3]) for v in FC.values()]
gm = pd.concat(G, axis=1).dropna().mean(axis=1).rolling(HOURS).mean()
T1 = gm.idxmax(); T0 = T1 - pd.Timedelta(hours=HOURS - 1)
print(f"common {HOURS} h window: {T0} .. {T1}")
fig = plt.figure(figsize=(16, 10.5), facecolor="white")
gs = fig.add_gridspec(2, len(CASES), height_ratios=(3, 1.15), hspace=0.08, wspace=0.16)
for k, (H, org, grp, m3, m4) in enumerate(CASES):
    gi = int(np.where(ST.group == grp)[0][0]); slug = ST.station[gi]
    R3 = pd.read_csv(P / f"sc3_new/sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
    sel = lambda r, m: float(r[(r.horizon_h == H) & (r.group == grp) & (r.client == org) & (r.m == m)
                               & (r.method == f"FedProx {MU}")].test_mae.iloc[0])
    mae3, mae4 = sel(R3, m3), sel(R4, m4)
    f3, f4, o, tt = FC[k]
    d = f3 - f4
    s0 = int(np.searchsorted(tt, T0)); e = int(np.searchsorted(tt, T1)) + 1; w = slice(s0, e); ok = ~np.isnan(o[w])
    wm3, wm4 = np.abs(f3[w] - o[w])[ok].mean(), np.abs(f4[w] - o[w])[ok].mean()
    ax = fig.add_subplot(gs[0, k]); bx = fig.add_subplot(gs[1, k], sharex=ax)
    ax.plot(tt[w], o[w], color="black", lw=2.0, label="Observed")
    ax.plot(tt[w], f3[w], color="#2a78d6", lw=2.0, ls="--", marker="o", ms=3,
            label=f"SC3 (correlation), m = {m3}: MAE {mae3:.2f} (window {wm3:.2f})")
    ax.plot(tt[w], f4[w], color="#e8822d", lw=2.0, ls="--", marker="s", ms=3,
            label=f"SC4 (distance), m = {m4}: MAE {mae4:.2f} (window {wm4:.2f})")
    ax.set_title(f"BMA, {grp}, {H}-hour ahead, FedProx $\\mu$={MU}", fontsize=15, fontweight="bold")
    ax.set_ylim(0, np.nanmax(np.r_[o[w], f3[w], f4[w]]) * 1.38)
    ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=13); ax.tick_params(labelsize=11.5)
    ax.legend(loc="upper left", fontsize=11.5, frameon=False); plt.setp(ax.get_xticklabels(), visible=False)
    bx.bar(tt[w], d[w], width=1 / 24 * 0.85, color=np.where(d[w] >= 0, "#2a78d6", "#e8822d"))
    bx.axhline(0, color="black", lw=0.8)
    lim = max(2.0, np.abs(d[w]).max() * 1.15); bx.set_ylim(-lim, lim)
    bx.set_ylabel("SC3 $-$ SC4\n" + r"($\mu$g/m$^3$)", fontsize=12); bx.tick_params(labelsize=11)
    bx.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 12)))
    bx.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    bx.grid(axis="y", alpha=0.25)
    rows.append({"H": H, "client": "BMA", "group": grp, "sc3_m": m3, "sc4_m": m4, "sc3_mae": round(mae3, 3),
                 "sc4_mae": round(mae4, 3), "window_start": str(tt[s0])[:16], "window_end": str(tt[e - 1])[:16],
                 "window_mae_sc3": round(float(wm3), 3), "window_mae_sc4": round(float(wm4), 3),
                 "window_mean_abs_gap": round(float(np.abs(d[w]).mean()), 2), "window_max_gap": round(float(np.abs(d[w]).max()), 1)})
    print(rows[-1], flush=True)
fig.suptitle(f"SC3 vs SC4 at the best m, same {HOURS} h test window ({T0:%d %b %H:%M} - {T1:%d %b %H:%M}) with the "
             "largest forecast difference (mean over 4 seeds)",
             fontsize=15, fontweight="bold", y=0.975)
OUT = P / "sc3_sc4_new_compare" / "sc3_vs_sc4_bestm_zoom"
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white", bbox_inches="tight")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", f"{OUT}.png/.csv")
