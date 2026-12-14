"""SC3 new vs SC4 new (GROUP level), 1 h or 6 h (--horizon), at the chosen settings:
    6 h: SC3 BMA/OpenAQ m = 4 FedProx 0.01; SC4 BMA m = 3 FedProx 0.01, OpenAQ m = 6 FedProx 0.01
    1 h:
    SC3: BMA m = 5 FedProx mu 0.01, OpenAQ m = 5 FedProx mu 0.01
    SC4: BMA m = 4 FedProx mu 0.01, OpenAQ m = 5 FedProx mu 0.1
All 6 district groups (rows) x BMA / OpenAQ (columns). NO training: saved round_50.pt weights of the 4 seeds run on the
test windows, forecast = mean over seeds. Per panel the 168 h test week with the largest mean |SC3 - SC4| is shown;
titles give each scenario's whole-test-period MAE (mean over 4 seeds, results CSVs).
Check: each seed's reproduced test MAE equals the saved per_location_fedavg_summary.csv value.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_chosen_h1_bigdiff.py --sc4_data D4 \
        2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_chosen_h1_bigdiff.log
-> sc3_sc4_new_compare/sc3_vs_sc4_chosen_h1_bigdiff.{png,csv}
"""
import argparse, os, sys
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
_p.add_argument("--horizon", type=int, default=1, choices=(1, 6))
_p.add_argument("--common", type=int, default=0,
                help="N hours: ONE common window for all panels (the N h with the largest mean |SC3-SC4| over panels)")
_p.add_argument("--full", action="store_true", help="plot the WHOLE test period (same period as the MAE in the legend)")
_p.add_argument("--start", default="", help="fixed window start (e.g. 2026-01-13), 168 h, same for all panels")
_p.add_argument("--case", default="chosen", choices=("chosen", "fedavg_m1", "overall", "sc3m5", "sc3m5fp"),
                help="fedavg_m1: both scenarios FedAvg, m = 1 (largest same-setting MAE gap)")
a = _p.parse_args()
H = a.horizon; SFX = "" if H == 1 else f"_h{H}"
CH = {1: {"SC3": {"bma": (5, "0.01"), "openaq": (5, "0.01")}, "SC4": {"bma": (4, "0.01"), "openaq": (5, "0.1")}},
      6: {"SC3": {"bma": (4, "0.01"), "openaq": (4, "0.01")}, "SC4": {"bma": (3, "0.01"), "openaq": (6, "0.01")}}}[H]
if a.case == "fedavg_m1":
    CH = {sc: {"bma": (1, "0"), "openaq": (1, "0")} for sc in ("SC3", "SC4")}
if a.case == "overall":                          # best by overall (ALL 6) MAE, fixed for all groups
    CH = {"SC3": {"bma": (6, "0.01"), "openaq": (5, "0")}, "SC4": {"bma": (3, "0.01"), "openaq": (5, "0.01")}}
if a.case == "sc3m5":                            # as "overall" but SC3 BMA m = 5 FedProx 0.01
    CH = {"SC3": {"bma": (5, "0.01"), "openaq": (5, "0")}, "SC4": {"bma": (3, "0.01"), "openaq": (5, "0.01")}}
if a.case == "sc3m5fp":                          # SC3 both clients m = 5 FedProx 0.01
    CH = {"SC3": {"bma": (5, "0.01"), "openaq": (5, "0.01")}, "SC4": {"bma": (3, "0.01"), "openaq": (5, "0.01")}}
TAG = a.case
METH = lambda mu: "FedAvg" if mu == "0" else f"FedProx {mu}"
SRC = {"SC3": (Path(a.sc3_data), P / f"sc3_new/sc3_new_runs_h{H}/runs", "sc3"),
       "SC4": (Path(a.sc4_data), P / "sc4_new/sc4_new_final/runs", "sc4")}
R3 = pd.read_csv(P / f"sc3_new/sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
RES = {"SC3": R3[R3.horizon_h == H], "SC4": R4[R4.horizon_h == H]}
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
SEEDS, HOURS = (7, 42, 123, 2024), 168
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
checks, rows = [], []


def local(f):                                   # False if the file is an iCloud-only placeholder (SF_DATALESS)
    return Path(f).exists() and not (os.stat(f).st_flags & 0x40000000)


class Missing(Exception):
    pass


def forecast(sc, org, gi, slug):
    m, mu = CH[sc][org]; D, RUNS, p = SRC[sc]; W = D / f"{p}_m{m}{SFX}"
    tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    out = []
    for s in SEEDS:
        R = RUNS / f"{p}_m{m}" / f"h{H}" / f"fl_s{s}_mu{mu}"
        if not local(R / f"{org}_weights" / slug / "round_50.pt"):
            raise Missing(f"{R.relative_to(P)}/{org}_weights/{slug}/round_50.pt")
        n = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
        n.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); n.eval()
        with torch.no_grad():
            Pr = n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
        if not local(R / "per_location_fedavg_summary.csv"):
            out.append(Pr[:, -1]); continue                # check skipped for this seed (summary in iCloud only)
        S = pd.read_csv(R / "per_location_fedavg_summary.csv")
        checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        out.append(Pr[:, -1])
    tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    return np.mean(out, 0), np.where(MSK[:, -1], OBS[:, -1], np.nan), tt


def partners(sc, org, grp):
    m = CH[sc][org][0]; D, _, p = SRC[sc]
    t = (D / f"{p}_m{m}{SFX}" / f"partners_{org}.txt").read_text().strip().splitlines()
    return dict(l.split(": ", 1) for l in t)[grp].replace(" Bangkok", "").replace("Northern Thonburi", "N. Thonburi").replace("Southern Thonburi", "S. Thonburi")


def lab(sc, org, grp=None):
    m, mu = CH[sc][org]
    s = ("FedAvg" if mu == "0" else f"FedProx $\\mu$={mu}") + f", m = {m}"
    return s + (f" [{partners(sc, org, grp)}]" if a.case == "fedavg_m1" else "")


FC, FILLED = {}, []
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for org in ("bma", "openaq"):
        try:
            f3, o, tt = forecast("SC3", org, gi, slug)
            try:
                f4, _, _ = forecast("SC4", org, gi, slug)
            except Missing:
                # m >= 5: SC3 and SC4 partner sets (and inputs) are identical, so with the same FL setting the SC4 model is
                # the SC3 model (verified: identical forecasts and results-CSV MAE where both exist). Use it for
                # iCloud-only SC4 weights.
                if not (CH["SC3"][org] == CH["SC4"][org] and CH["SC4"][org][0] >= 5):
                    raise
                f4 = f3.copy(); FILLED.append(f"{org} {grp}")
            FC[(gi, org)] = (f3, f4, o, tt)
        except Missing as ex:
            FC[(gi, org)] = ex
CW = None
if a.start:
    CW = (pd.Timestamp(a.start), pd.Timestamp(a.start) + pd.Timedelta(hours=HOURS - 1))
elif a.common:
    HOURS = a.common
    G = [pd.Series(np.abs(v[0] - v[1]), index=v[3]) for v in FC.values() if not isinstance(v, Exception)]
    gm = pd.concat(G, axis=1).mean(axis=1).rolling(HOURS).mean()
    CW = (gm.idxmax() - pd.Timedelta(hours=HOURS - 1), gm.idxmax())
    print(f"common {HOURS} h window: {CW[0]} .. {CW[1]}, mean |SC3-SC4| over {len(G)} panels = {gm.max():.2f}")
fig, axes = plt.subplots(6, 2, figsize=(22, 21) if a.full else (16, 21), facecolor="white")
LW = (1.0, 0.9) if a.full else (1.7, 1.6)
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        ax = axes[gi, j]
        try:
            if isinstance(FC[(gi, org)], Exception):
                raise FC[(gi, org)]
            f3, f4, o, tt = FC[(gi, org)]
        except Missing as ex:
            print(f"{grp:18s} {title:6s}: SKIPPED, iCloud-only file {ex}", flush=True)
            ax.text(0.5, 0.5, f"{title}, {grp}\nnot plotted: saved weights still in iCloud", ha="center", va="center",
                    transform=ax.transAxes, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
            rows.append({"group": grp, "client": title, "note": "skipped: weights iCloud-only"}); continue
        mae = {sc: float(RES[sc][(RES[sc].group == grp) & (RES[sc].client == org) & (RES[sc].m == CH[sc][org][0])
                                 & (RES[sc].method == METH(CH[sc][org][1]))].test_mae.iloc[0]) for sc in RES}
        d = np.abs(f3 - f4); g = pd.Series(d).rolling(HOURS).mean().values
        e = int(np.nanargmax(g)) + 1; s0 = e - HOURS
        if CW is not None:
            s0 = int(np.searchsorted(tt, CW[0])); e = s0 + HOURS
        if a.full:
            s0, e = 0, len(tt)
        ax.plot(tt[s0:e], o[s0:e], color="black", lw=LW[0], label="Observed")
        ax.plot(tt[s0:e], f3[s0:e], color="#2a78d6", lw=LW[1], ls="--", label=f"SC3, MAE {mae['SC3']:.2f}")
        ax.plot(tt[s0:e], f4[s0:e], color="#e8822d", lw=LW[1], ls="--", label=f"SC4, MAE {mae['SC4']:.2f}")
        ax.set_title(f"{title}, {grp}\nSC3: {lab('SC3', org, grp)}  |  SC4: {lab('SC4', org, grp)}", fontsize=13, fontweight="bold")
        ax.set_ylim(0, np.nanmax(np.r_[o[s0:e], f3[s0:e], f4[s0:e]]) * 1.35)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=11)
        if a.full:
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        elif HOURS <= 72:
            ax.xaxis.set_major_locator(mdates.HourLocator(byhour=(0, 12))); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M"))
        else:
            ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        if gi == 5:
            ax.set_xlabel("Date (2026)", fontsize=12)
        ax.legend(loc="upper right", fontsize=11, frameon=False, ncol=3)
        rows.append({"group": grp, "client": title, "sc3_mae": round(mae["SC3"], 3), "sc4_mae": round(mae["SC4"], 3),
                     "mean_gap_test": round(float(d.mean()), 3), "week_gap": round(float(g[e - 1]), 3),
                     "max_hour_gap": round(float(d.max()), 2), "max_hour_time": str(tt[int(np.argmax(d))])[:16],
                     "week_start": str(tt[s0])[:16], "week_end": str(tt[e - 1])[:16],
                     "window_gap": round(float(d[s0:e].mean()), 3), "window_max_hour": round(float(d[s0:e].max()), 2),
                     "window_mae_sc3": round(float(np.nanmean(np.abs(f3[s0:e] - o[s0:e]))), 3),
                     "window_mae_sc4": round(float(np.nanmean(np.abs(f4[s0:e] - o[s0:e]))), 3)})
        print(pd.DataFrame(rows[-1:]).to_string(index=False, header=len(rows) == 1), flush=True)
fig.suptitle(f"SC3 vs SC4 (group level), {H}-hour horizon: observed vs forecasted PM$_{{2.5}}$, "
             + ("whole test period" if a.full else f"{CW[0]:%d %b} - {CW[1] + pd.Timedelta(hours=1):%d %b}" if a.start else
                f"common {HOURS} h window with the largest SC3-SC4 difference" if CW is not None else
                "test week with the largest SC3-SC4 difference") + " (mean over 4 seeds)", fontsize=15, fontweight="bold", y=0.997)
fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.3)
OUT = P / "sc3_sc4_new_compare" / (f"sc3_vs_sc4_{TAG}_h{H}_bigdiff" + ("_fullperiod" if a.full else f"_{a.start}" if a.start else f"_common{HOURS}h" if CW is not None else ""))
fig.savefig(f"{OUT}.png", dpi=220, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print("SC4 filled from identical SC3 model (iCloud-only SC4 weights):", FILLED or "none")
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", f"{OUT}.png/.csv")
