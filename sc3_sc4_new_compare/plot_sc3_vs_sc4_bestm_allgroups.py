"""SC3 new vs SC4 new (GROUP level), ALL 6 groups x BMA / OpenAQ, each scenario at ITS OWN best FL setting and best m
per group and client (lowest test MAE over m = 1..6 and FedAvg / FedProx 0.01 / 0.1 / 1.0, mean over 4 seeds). ONE common window for all panels: the HOURS-long window with
the largest mean normalised |SC3 - SC4| (each panel's |gap| / its whole-test mean, averaged over panels). Each panel:
observed + SC3 + SC4 forecast, strip below: SC3 - SC4. NO training: saved round_50.pt weights of the 4 seeds, forecast =
mean over seeds, value H hours ahead. Check: reproduced seed MAE == saved per_location_fedavg_summary.csv value.

    cd <project> && python3 -u sc3_sc4_new_compare/plot_sc3_vs_sc4_bestm_allgroups.py --horizon 6 --sc3_data D3 --sc4_data D4 \
        2>&1 | tee sc3_sc4_new_compare/sc3_vs_sc4_bestm_allgroups_h6.log
-> sc3_sc4_new_compare/sc3_vs_sc4_bestm_allgroups_h{H}.{png,csv}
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
_p.add_argument("--horizon", type=int, default=6, choices=(1, 6, 24))
_p.add_argument("--hours", type=int, default=72)
_p.add_argument("--sc3_data", default=str(P / "sc3_new/data/group"))
_p.add_argument("--sc4_data", default=str(P / "sc4_new/data/group"))
_p.add_argument("--partial", action="store_true",
                help="if some seeds' weights are iCloud-only, average the seeds that are local (marked in the panel)")
_p.add_argument("--subtitle_fs", type=float, default=13, help="font size of the settings line (SC3: ... | SC4: ...)")
_p.add_argument("--title_fs", type=float, default=13, help="panel title font size (group name line); settings line smaller")
_p.add_argument("--legend_fs", type=float, default=10.5, help="legend font size (Times New Roman)")
_p.add_argument("--yfixed", default="", help="fixed y-range for ALL panels, e.g. '20,120' (implies --sharey, legend top right)")
_p.add_argument("--sharey", action="store_true",
                help="one y-axis for all BMA panels and one for all OpenAQ panels (fitted to the window, grid every 5)")
_p.add_argument("--nostrip", action="store_true", help="time series only, without the SC3 - SC4 strip below each panel")
_p.add_argument("--ystep", type=float, default=None, help="y-axis tick step (e.g. 5: 20, 25, 30, ...) with taller panels")
_p.add_argument("--ymin", type=float, default=None, help="y-axis lower limit (e.g. 20) instead of 0")
_p.add_argument("--tight", action="store_true", help="y-axis fitted to the data range (not from 0) to make small gaps visible")
_p.add_argument("--start", default="", help="fixed window start, e.g. '2026-01-14 00:00' (default: largest-gap window)")
_p.add_argument("--case", default="best", choices=("best", "m5mu", "m4bma"),
                help="best: each scenario's best (FL, m) per group; m5mu: fixed for all groups: SC3 BMA/OpenAQ "
                     "m = 5 FedProx 0.01; SC4 BMA m = 5 FedProx 0.01, OpenAQ m = 5 FedProx 0.1")
a = _p.parse_args()
if a.yfixed:
    a.sharey = True
FIXED = {"SC3": {"bma": ("FedProx 0.01", 5), "openaq": ("FedProx 0.01", 5)},
         "SC4": {"bma": ("FedProx 0.01", 5), "openaq": ("FedProx 0.1", 5)}}
if a.case == "m4bma":                  # BMA m = 4 FedProx 0.01 in both (only the partner rule differs)
    FIXED["SC3"]["bma"] = FIXED["SC4"]["bma"] = ("FedProx 0.01", 4)
H, HOURS, SFX = a.horizon, a.hours, ("" if a.horizon == 1 else f"_h{a.horizon}")
FL = {"FedAvg": "0", "FedProx 0.01": "0.01", "FedProx 0.1": "0.1", "FedProx 1.0": "1.0"}
SEEDS = (7, 42, 123, 2024)
R3 = pd.read_csv(P / f"sc3_new/sc3_new_runs_h{H}" / ("results_sc3_new.csv" if H == 1 else f"results_sc3_new_h{H}.csv"))
R4 = pd.read_csv(P / "sc4_new/sc4_new_final/results_sc4_new_m1-2-3-4-5-6_h1-6-24.csv")
RES = {"SC3": R3[R3.horizon_h == H], "SC4": R4[R4.horizon_h == H]}
ST = pd.read_csv(P / "sc3_new/data/group/prepared/bma_stations.csv")
torch.set_num_threads(1)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
checks, rows, NSEED = [], [], {}


def local(f):                                   # False if the file is an iCloud-only placeholder (SF_DATALESS)
    return Path(f).exists() and not (os.stat(f).st_flags & 0x40000000)


class Missing(Exception):
    pass


def forecast(sc, org, gi, slug, m, mu):
    p = sc.lower(); W = Path(a.sc3_data if sc == "SC3" else a.sc4_data) / f"{p}_m{m}{SFX}"
    RUNS = P / f"sc3_new/sc3_new_runs_h{H}/runs" if sc == "SC3" else P / "sc4_new/sc4_new_final/runs"
    tr = WindowedDataset(W / f"{org}_train.npz", station_indices=[gi])
    te = WindowedDataset(W / f"{org}_test.npz", feat_mean=tr.feat_mean, feat_std=tr.feat_std, station_indices=[gi])
    X, Xm = torch.from_numpy(te.X), torch.from_numpy(te.X_mask)
    OBS = te.Y[:, :, 0, 0] * te.pm25_std + te.pm25_mean; MSK = te.Y_mask[:, :, 0, 0]
    out = []
    for s in SEEDS:
        R = RUNS / f"{p}_m{m}" / f"h{H}" / f"fl_s{s}_mu{mu}"
        if not local(R / f"{org}_weights" / slug / "round_50.pt"):
            if a.partial:
                continue
            raise Missing(f"{R.relative_to(P)}/{org}_weights/{slug}/round_50.pt")
        n = PlainLSTM(X.shape[-1], 16, 1, te.Y.shape[1], 0.3)
        n.load_state_dict(torch.load(R / f"{org}_weights" / slug / "round_50.pt", map_location="cpu")); n.eval()
        with torch.no_grad():
            Pr = n(X, Xm).numpy()[:, :, 0, 0] * te.pm25_std + te.pm25_mean
        if local(R / "per_location_fedavg_summary.csv"):
            S = pd.read_csv(R / "per_location_fedavg_summary.csv")
            checks.append(abs(float(np.abs(Pr - OBS)[MSK].mean()) - float(S[(S.location == slug) & (S.org == org)].test_mae.iloc[0])))
        out.append(Pr[:, -1])
    if not out:
        raise Missing(f"no local weights for {sc} {org} {slug}")
    tt = pd.to_datetime(np.load(W / f"{org}_test.npz")["target_time"]) + pd.Timedelta(hours=H - 1)
    NSEED[(sc, org, slug)] = len(out)
    return np.mean(out, 0), np.where(MSK[:, -1], OBS[:, -1], np.nan), tt


def short(meth, m):
    return ("FedAvg" if meth == "FedAvg" else meth.replace("FedProx ", "FedProx $\\mu$=")) + f", m={m}"


FC = {}
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for org in ("bma", "openaq"):
        best = {}
        for sc in RES:
            t = RES[sc]; t = t[(t.group == grp) & (t.client == org) & t.method.isin(FL)]
            if a.case in ("m5mu", "m4bma"):
                meth, m = FIXED[sc][org]; t = t[(t.method == meth) & (t.m == m)]
            r = t.loc[t.test_mae.idxmin()]; best[sc] = (r.method, int(r.m), float(r.test_mae))
        try:
            f3, o, tt = forecast("SC3", org, gi, slug, best["SC3"][1], FL[best["SC3"][0]])
            f4, _, _ = forecast("SC4", org, gi, slug, best["SC4"][1], FL[best["SC4"][0]])
            FC[(gi, org)] = (f3, f4, o, tt, best)
        except Missing as ex:
            FC[(gi, org)] = (ex, best); print(f"{grp} {org}: SKIPPED, iCloud-only {ex}", flush=True)
ok_panels = [v for v in FC.values() if len(v) == 5 and np.abs(v[0] - v[1]).mean() > 1e-6]
G = [pd.Series(np.abs(v[0] - v[1]) / np.abs(v[0] - v[1]).mean(), index=v[3]) for v in ok_panels]
gm = pd.concat(G, axis=1).dropna().mean(axis=1).rolling(HOURS).mean()
gm = gm[gm.index >= gm.index[0] + pd.Timedelta(hours=48 + HOURS)]      # skip the first 2 test days (start-up hours)
T1 = gm.idxmax(); T0 = T1 - pd.Timedelta(hours=HOURS - 1)
if a.start:
    T0 = pd.Timestamp(a.start); T1 = T0 + pd.Timedelta(hours=HOURS - 1)
print(f"common {HOURS} h window: {T0} .. {T1}", flush=True)

YL = {}
if a.sharey:                                      # common y-range per client over the 6 groups, in the window
    for org in ("bma", "openaq"):
        vals = []
        for (gi_, org_), v in FC.items():
            if org_ == org and len(v) == 5:
                f3_, f4_, o_, tt_ = v[:4]
                ww = slice(int(np.searchsorted(tt_, T0)), int(np.searchsorted(tt_, T1)) + 1)
                vals.append(np.r_[o_[ww], f3_[ww], f4_[ww]])
        vals = np.concatenate(vals); lo = np.floor((np.nanmin(vals) - 1) / 5) * 5; hi = np.nanmax(vals)
        YL[org] = (lo, hi + 0.36 * (hi - lo))
        if a.yfixed:
            lo_f, hi_f = (float(x) for x in a.yfixed.split(","))
            print(f"{org}: data in window {np.nanmin(vals):.1f} .. {np.nanmax(vals):.1f}; fixed y-axis {lo_f:g} .. {hi_f:g}"
                  + ("  (WARNING: some values outside the axis)" if np.nanmin(vals) < lo_f or np.nanmax(vals) > hi_f else ""))
            YL[org] = (lo_f, hi_f)
    print("shared y-ranges:", {k: (round(v[0], 1), round(v[1], 1)) for k, v in YL.items()}, flush=True)
TALL = bool(a.ystep) and not a.tight
BIGT = a.title_fs > 13
fig = plt.figure(figsize=(18, 60) if TALL else ((17, 33) if BIGT else (17, 26)) if a.nostrip else (17, 32), facecolor="white")
outer = fig.add_gridspec(6, 2, hspace=(0.62 if a.title_fs > 13 else 0.42) if a.nostrip else 0.36, wspace=0.17)
for gi, (slug, grp) in enumerate(zip(ST.station, ST.group)):
    for j, (org, title) in enumerate((("bma", "BMA"), ("openaq", "OpenAQ"))):
        inner = outer[gi, j].subgridspec(2, 1, height_ratios=(5, 1.0) if TALL else (3, 1.1), hspace=0.04 if TALL else 0.06)
        if a.nostrip:
            ax = fig.add_subplot(outer[gi, j]); bx = None
        else:
            ax = fig.add_subplot(inner[0]); bx = fig.add_subplot(inner[1], sharex=ax)
        v = FC[(gi, org)]
        if len(v) == 2:
            ax.text(0.5, 0.5, f"{title}, {grp}\nnot plotted: SC4 weights still in iCloud", ha="center", va="center",
                    transform=ax.transAxes, fontsize=13); ax.set_xticks([]); ax.set_yticks([])
            if bx is not None:
                bx.axis("off")
            rows.append({"group": grp, "client": title, "note": "skipped: weights iCloud-only"}); continue
        f3, f4, o, tt, best = v; d = f3 - f4
        s0 = int(np.searchsorted(tt, T0)); e = int(np.searchsorted(tt, T1)) + 1; w = slice(s0, e); okk = ~np.isnan(o[w])
        wm3, wm4 = np.abs(f3[w] - o[w])[okk].mean(), np.abs(f4[w] - o[w])[okk].mean()
        ax.plot(tt[w], o[w], color="black", lw=1.9, label="Observed")
        ax.plot(tt[w], f3[w], color="#2a78d6", lw=1.8, ls="--", marker="o", ms=2.5,
                label=f"SC3: MAE {best['SC3'][2]:.3f}")
        n4 = NSEED[("SC4", org, slug)]; n3 = NSEED[("SC3", org, slug)]
        ax.plot(tt[w], f4[w], color="#e8822d", lw=1.8, ls="--", marker="s", ms=2.5,
                label=f"SC4: MAE {best['SC4'][2]:.3f}" + ("" if n4 == 4 else f"  [{n4} of 4 seeds]"))
        if a.title_fs > 13:                       # big group-name line, settings line below it in a smaller font
            ax.set_title(f"{title}, {grp}", fontsize=a.title_fs, fontweight="bold", pad=a.subtitle_fs * 1.55)
            ax.text(0.5, 1.012, f"SC3: {short(*best['SC3'][:2])}  |  SC4: {short(*best['SC4'][:2])}", transform=ax.transAxes,
                    ha="center", va="bottom", fontsize=a.subtitle_fs, fontweight="bold")
        else:
            ax.set_title(f"{title}, {grp}\nSC3: {short(*best['SC3'][:2])}  |  SC4: {short(*best['SC4'][:2])}",
                         fontsize=13, fontweight="bold")
        if a.sharey:
            ax.set_ylim(*YL[org])
            span = YL[org][1] - YL[org][0]
            ax.yaxis.set_major_locator(plt.MultipleLocator(10 if span > 90 else 5))
            ax.yaxis.set_minor_locator(plt.MultipleLocator(5))
            ax.grid(axis="y", which="both", color="#dddddd", lw=0.6, zorder=0); ax.tick_params(axis="y", labelsize=10)
        elif a.ymin is not None:
            hi = np.nanmax(np.r_[o[w], f3[w], f4[w]]); lo = min(a.ymin, np.floor(np.nanmin(np.r_[o[w], f3[w], f4[w]]) / 5) * 5)
            ax.set_ylim(lo, hi + 0.42 * (hi - lo))
        elif a.tight:
            lo, hi = np.nanmin(np.r_[o[w], f3[w], f4[w]]), np.nanmax(np.r_[o[w], f3[w], f4[w]])
            if a.ystep:                       # fitted to the data, on whole tick steps, room above for the legend
                lo = np.floor((lo - 1) / a.ystep) * a.ystep
                ax.set_ylim(lo, hi + 0.38 * (hi - lo))
            else:
                ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.55 * (hi - lo))
        else:
            ax.set_ylim(0, np.nanmax(np.r_[o[w], f3[w], f4[w]]) * 1.42)
        ax.set_ylabel(r"PM$_{2.5}$ ($\mu$g/m$^3$)", fontsize=12); ax.tick_params(labelsize=11)
        if a.ystep and not a.sharey:
            ax.yaxis.set_major_locator(plt.MultipleLocator(a.ystep)); ax.tick_params(axis="y", labelsize=9 if not TALL else 9.5)
            ax.grid(axis="y", color="#dddddd", lw=0.6, zorder=0)
        ax.legend(loc="upper right" if a.yfixed else "upper left", fontsize=a.legend_fs, frameon=bool(a.yfixed), framealpha=0.9,
                  ncol=1, handlelength=1.4, borderpad=0.25, labelspacing=0.1, borderaxespad=0.3, handletextpad=0.5,
                  prop={"family": "serif", "size": a.legend_fs})
        if a.nostrip:
            ax.xaxis.set_major_locator((mdates.DayLocator(interval=2) if HOURS > 200 else mdates.HourLocator(byhour=(0, 6, 12, 18) if HOURS <= 48 else (0, 12) if HOURS <= 96 else (0,))))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b" if HOURS > 200 else "%d %b\n%H:%M")); ax.tick_params(axis="x", labelsize=10.5)
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
        if bx is not None:
            bx.bar(tt[w], d[w], width=1 / 24 * 0.85, color=np.where(d[w] >= 0, "#2a78d6", "#e8822d"))
            bx.axhline(0, color="black", lw=0.8)
            lim = max(2.0, np.abs(d[w]).max() * 1.15); bx.set_ylim(-lim, lim)
            bx.set_ylabel("SC3$-$SC4", fontsize=11); bx.tick_params(labelsize=10.5); bx.grid(axis="y", alpha=0.25)
            bx.xaxis.set_major_locator((mdates.DayLocator(interval=2) if HOURS > 200 else mdates.HourLocator(byhour=(0, 6, 12, 18) if HOURS <= 48 else (0, 12) if HOURS <= 96 else (0,))))
            bx.xaxis.set_major_formatter(mdates.DateFormatter("%d %b" if HOURS > 200 else "%d %b\n%H:%M"))
        rows.append({"group": grp, "client": title,
                     "sc3": f"{best['SC3'][0]} m={best['SC3'][1]}", "sc3_mae": round(best["SC3"][2], 3),
                     "sc4": f"{best['SC4'][0]} m={best['SC4'][1]}", "sc4_mae": round(best["SC4"][2], 3),
                     "window_mae_sc3": round(float(wm3), 3), "window_mae_sc4": round(float(wm4), 3),
                     "window_mean_abs_gap": round(float(np.abs(d[w]).mean()), 2),
                     "window_max_gap": round(float(np.abs(d[w]).max()), 1),
                     "test_mean_abs_gap": round(float(np.abs(d).mean()), 3), "sc3_seeds": n3, "sc4_seeds": n4})
        print(rows[-1], flush=True)
fig.suptitle(f"SC3 vs SC4 (group level), {H}-hour horizon, "
             + ("each at its own best FL setting and best m per group" if a.case == "best" else
                ("SC3 m = 5, FedProx $\\mu$=0.01 | SC4 m = 5, BMA FedProx $\\mu$=0.01, OpenAQ FedProx $\\mu$=0.1" if a.case == "m5mu" else
                 "BMA: SC3 and SC4 m = 4, FedProx $\\mu$=0.01 | OpenAQ: SC3 m = 5, FedProx $\\mu$=0.01, SC4 m = 5, FedProx $\\mu$=0.1")) +
             f"\nsame {HOURS} h window ({T0:%d %b %H:%M} - {T1:%d %b %H:%M}), mean over 4 seeds, MAE = whole test period"
             + (f", same y-axis {a.yfixed.replace(',', ' to ')} for all panels" if a.yfixed else
                ", same y-axis for all BMA panels and for all OpenAQ panels" if a.sharey else
                ", y-axis zoomed to the data range" if a.tight else f", y-axis from {a.ymin:g}" if a.ymin is not None else "")
             + (" (panels marked [k of 4 seeds]: remaining SC4 weights iCloud-only)" if a.partial and any(v < 4 for v in NSEED.values()) else ""),
             fontsize=15, fontweight="bold", y=0.997)
fig.subplots_adjust(top=0.975 if TALL else (0.958 if BIGT else 0.952) if a.nostrip else 0.962, bottom=0.015 if TALL else 0.025, left=0.06, right=0.985)
OUT = P / "sc3_sc4_new_compare" / ((f"sc3_vs_sc4_bestm_allgroups_h{H}" if a.case == "best" else f"sc3_vs_sc4_{a.case}_allgroups_h{H}")
                                     + (f"_tight{HOURS}h" if a.tight else f"_{HOURS}h" if HOURS != 72 else "") + (f"_y{a.ymin:g}" if a.ymin is not None else "") + (f"_step{a.ystep:g}" if a.ystep else "") + ("_nostrip" if a.nostrip else "") + (("_y" + a.yfixed.replace(",", "-")) if a.yfixed else "_sharey" if a.sharey else "")
                                     + ("_partial" if a.partial and any(v < 4 for v in NSEED.values()) else ""))
fig.savefig(f"{OUT}.png", dpi=200, facecolor="white")          # PNG only
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
print(f"check: reproduced vs saved test MAE, max |diff| over {len(checks)} seed runs = {max(checks):.2e}")
assert max(checks) < 1e-3
print("saved ->", f"{OUT}.png/.csv")
