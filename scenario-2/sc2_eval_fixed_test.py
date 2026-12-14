"""SC2 test-only evaluation on the fixed OpenAQ test data -- NO training. The saved models (models.pt, 4 seeds) of the
figure's configurations are re-run on the old test windows (windowed_stuck12, what the models were scored on) and on
new test windows rebuilt from data/ with the existing prepare_data.py + build_windows.py.

The 7 edited OpenAQ files (test rows = API PM2.5) had the weather columns pasted in row order, so after the first
missing API hour each row carries an earlier hour's weather. In training and in the other 43 zones the OpenAQ weather
is the BMA file's weather of the same hour, so in a staging copy (sc2_fixed_test/raw; data/ is not touched) the test
rows of these 7 files take WS/WD/Temp/RH/BP from the zone's BMA file at the same timestamp.

Standardization uses the ORIGINAL training windows (windowed_stuck12/*_train.npz), exactly as in training.

    python3 -u sc2_eval_fixed_test.py 2>&1 | tee sc2_fixed_test/eval.log
"""
import glob, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from model_lstm_plain import PlainLSTM

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = HERE / "sc2_fixed_test"
WX = ["WS", "WD", "Temp", "RH", "BP"]
TEST_LO, TEST_HI = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")
EDITED = {"FIXED_din_daeng.xlsx": "Din Daeng_CLEANED.xlsx", "FIXED_nong_chok.xlsx": "Nong Chok_CLEANED.xlsx",
          "FIXED_khlong_san.xlsx": "Khlong San_CLEANED.xlsx", "FIXED_Samphanthawong.xlsx": "Samphanthawong_CLEANED.xlsx",
          "FIXED_chatuchak.xlsx": "Chatuchak_CLEANED.xlsx", "FIXED_khlong_samwa.xlsx": "Khlong Sam Wa_CLEANED.xlsx",
          "FIXED_nong_khaem.xlsx": "Nong Khaem_CLEANED.xlsx"}
ZONES7 = ["dindaeng", "nongchok", "khlongsan", "samphanthawong", "chatuchak", "khlongsamwa", "nongkhaem"]
SEEDS = ["7", "42", "123", "2024"]
FL = "config_runs/h16_b32_lr0.01_dr0.3/sc2_fl_h16b32_a0.01_p0.3_adam_r50le2_s{s}_mu"
RUNS = {  # method: {org: (folder pattern, hidden, dropout)} -- the configurations of the SC2 bar figure
    "Local": {"bma": ("config_runs/h8_b32/sc2_local_h8b32_a0.001_p0.3_adam_e100_s{s}", 8, 0.3),
              "openaq": ("config_runs/h16_b32_lr0.01_dr0.3/sc2_local_h16b32_a0.01_p0.3_adam_e100_s{s}", 16, 0.3)},
    **{name: {org: (FL + mu, 16, 0.3) for org in ("bma", "openaq")}
       for name, mu in (("FedAvg mu=0", "0"), ("FedProx mu=0.01", "0.01"), ("FedProx mu=0.1", "0.1"), ("FedProx mu=1.0", "1.0"))},
}


def read_raw(f):
    d = pd.read_excel(f)
    d["Date"] = d.Date.map(lambda x: x.strftime("%Y-%m-%d") if hasattr(x, "strftime") else str(x)[:10])
    d["Time"] = d.Time.map(lambda x: x.strftime("%H:%M") if hasattr(x, "strftime") else str(x)[:5])
    return d, pd.DatetimeIndex(pd.to_datetime(d.Date + " " + d.Time))


# ------------------------------------------------------------------ 1) staging copy of data/
print("1) staging raw data ->", OUT / "raw")
(OUT / "raw" / "openaq").mkdir(parents=True, exist_ok=True)
if not (OUT / "raw" / "bma").exists():
    os.symlink(DATA / "bma", OUT / "raw" / "bma")
for f in sorted((DATA / "openaq ").glob("*.xlsx")):
    dst = OUT / "raw" / "openaq" / f.name
    if f.name in EDITED or f.name.startswith("~$") or dst.exists():
        continue
    os.symlink(f, dst)
for fo, fb in EDITED.items():
    o, ot = read_raw(DATA / "openaq " / fo)
    b, bt = read_raw(DATA / "bma" / fb)
    bw = b.set_index(bt)[WX]
    bw = bw[~bw.index.duplicated()]
    te = (ot >= TEST_LO) & (ot < TEST_HI)
    before = o.loc[te, "Temp"].to_numpy(float)
    o.loc[te, WX] = bw.reindex(ot[te]).to_numpy()
    o.to_csv(OUT / "raw" / "openaq" / fo.replace(".xlsx", ".csv"), index=False)
    print(f"  {fo:28s} {te.sum():4d} test rows: weather from {fb} at the same hour "
          f"(Temp changed in {np.mean(np.abs(before - o.loc[te, 'Temp'].to_numpy(float)) > 1e-9) * 100:.0f}% of rows)")

# ------------------------------------------------------------------ 2) existing pipeline
for cmd in ([sys.executable, "-u", "prepare_data.py", "--root", str(OUT / "raw"), "--outdir", str(OUT / "prepared"),
             "--stuck_hours", "12"],
            [sys.executable, "-u", "build_windows.py", "--prepared_dir", str(OUT / "prepared"), "--outdir", str(OUT / "windowed")]):
    print("\n2) running", " ".join(cmd[2:]))
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    print("\n".join(l for l in r.stdout.splitlines() if "stuck >=" not in l))
    if r.returncode:
        sys.exit(r.stderr)

# ------------------------------------------------------------------ 3) what changed vs the models' data
print("\n3) rebuilt prepared data vs prepared_stuck12 (the data the models were trained and scored on)")
for org in ("bma", "openaq"):
    A = np.load(HERE / "prepared_stuck12" / f"{org}_data.npz", allow_pickle=True)
    B = np.load(OUT / "prepared" / f"{org}_data.npz", allow_pickle=True)
    t = pd.to_datetime(pd.read_csv(HERE / "prepared_stuck12" / f"{org}_timestamps.csv").iloc[:, 0])
    tb = pd.to_datetime(pd.read_csv(OUT / "prepared" / f"{org}_timestamps.csv").iloc[:, 0])
    assert list(A["stations"]) == list(B["stations"]) and t.equals(tb), f"{org}: stations or timeline differ"
    st = list(A["stations"])
    for lab, lo, hi in (("train", "2024-08-31", "2025-04-01"), ("test", "2025-12-31", "2026-04-01")):
        s = ((t >= lo) & (t < hi)).to_numpy()
        da, db = A["data"][s], B["data"][s]
        diff = ~((da == db) | (np.isnan(da) & np.isnan(db)))          # (T, N, F)
        pm, wx = diff[:, :, 0].sum(0), diff[:, :, 1:].any(-1).sum(0)
        ch = [f"{st[i]} (PM2.5 {pm[i]} h, weather {wx[i]} h)" for i in np.flatnonzero(pm + wx)]
        print(f"  {org:6s} {lab:5s}: {len(ch)} zones differ" + (": " + ", ".join(ch) if ch else ""))

# ------------------------------------------------------------------ 4) evaluate saved models, old vs new test
mt = pd.read_csv(HERE / "matched_stuck12" / "matched_stations.csv").set_index("station")


def arrays(p):
    d = np.load(p, allow_pickle=True)
    return {k: d[k] for k in ("X", "X_mask", "Y", "Y_mask")}


def zone(a, i, mean=None, std=None):
    """one zone's windows, standardized exactly as common_train.WindowedDataset does"""
    X, Xm = a["X"][:, :, [i], :].astype(np.float32), a["X_mask"][:, :, [i], :].astype(bool)
    Y, Ym = a["Y"][:, :, [i], :].astype(np.float32), a["Y_mask"][:, :, [i], :].astype(bool)
    if mean is None:
        F = X.shape[-1]
        fx, fm = X.reshape(-1, F), Xm.reshape(-1, F)
        mean, std = np.zeros(F, dtype=np.float32), np.ones(F, dtype=np.float32)
        for f in range(F):
            v = fx[fm[:, f], f]
            if len(v):
                mean[f], std[f] = v.mean(), max(v.std(), 1e-6)
        return mean, std
    X = np.where(Xm, (X - mean) / std, 0.0).astype(np.float32)
    Y = np.where(Ym, (Y - mean[0]) / std[0], 0.0).astype(np.float32)
    return X, Xm, Y, Ym


rows = []
for org in ("bma", "openaq"):
    tr = arrays(HERE / "windowed_stuck12" / f"{org}_train.npz")
    stats = {z: zone(tr, int(mt.loc[z, f"{org}_index"])) for z in mt.index}
    del tr
    tests = {"old": arrays(HERE / "windowed_stuck12" / f"{org}_test.npz"), "new": arrays(OUT / "windowed" / f"{org}_test.npz")}
    T = {(v, z): zone(a, int(mt.loc[z, f"{org}_index"]), *stats[z]) for v, a in tests.items() for z in mt.index}
    for method, cfg in RUNS.items():
        pat, hid, dr = cfg[org]
        for s in SEEDS:
            d = glob.glob(str(HERE / pat.format(s=s)))
            assert len(d) == 1, (pat, s, d)
            st = torch.load(f"{d[0]}/models.pt", map_location="cpu", weights_only=False)[org]
            summ = next(pd.read_csv(f) for f in (f"{d[0]}/summary.csv", f"{d[0]}/per_location_fedavg_summary.csv")
                        if os.path.exists(f)).rename(columns={"location": "district"})
            summ = summ[summ.org == org].set_index("district").test_mse
            for z in mt.index:
                mean, std = stats[z]
                rec = {"org": org, "method": method, "seed": s, "zone": z, "summary_mse": summ[z]}
                for v in ("old", "new"):
                    X, Xm, Y, Ym = T[(v, z)]
                    m = PlainLSTM(X.shape[-1], hid, 1, Y.shape[1], dr); m.load_state_dict(st[z]); m.eval()
                    with torch.no_grad():
                        p = np.concatenate([m(torch.from_numpy(X[b:b + 512]), torch.from_numpy(Xm[b:b + 512])).numpy()
                                            for b in range(0, len(X), 512)]).reshape(-1)
                    ok = Ym.reshape(-1)
                    e = (p * std[0] + mean[0])[ok] - (Y.reshape(-1) * std[0] + mean[0])[ok]
                    rec[f"{v}_mse"], rec[f"{v}_n"] = float(np.mean(e ** 2)), int(ok.sum())
                rows.append(rec)
        print(f"  evaluated {org} {method}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(OUT / "eval_per_zone_seed.csv", index=False)

print("\n4a) check: old-test MSE recomputed from models.pt vs the run summary files (max |diff| over 50 zones x 4 seeds)")
for (org, method), g in R.groupby(["org", "method"], sort=False):
    print(f"  {org:6s} {method:16s} {np.abs(g.old_mse - g.summary_mse).max():.1e}")

Z = R.groupby(["org", "method", "zone"], sort=False)[["old_mse", "new_mse", "old_n", "new_n"]].mean()
print("\n4b) the 7 fixed zones: test MSE (4-seed mean), old test data -> fixed test data")
for org in ("bma", "openaq"):
    print(f"\n  {org.upper()}")
    print("  " + f"{'zone':15s} {'targets':>11s} " + " ".join(f"{m:>17s}" for m in RUNS))
    for z in ZONES7:
        n = Z.loc[(org, "Local", z)]
        print("  " + f"{z:15s} {int(n.old_n):5d}->{int(n.new_n):<5d} " +
              " ".join(f"{Z.loc[(org, m, z)].old_mse:7.2f}->{Z.loc[(org, m, z)].new_mse:<7.2f}" for m in RUNS))

print("\n4c) mean over 50 zones (mean of seed values +- SD across the 4 seeds), old -> fixed test data")
S = R.groupby(["org", "method", "seed"], sort=False)[["old_mse", "new_mse"]].mean()
for org in ("bma", "openaq"):
    for m in RUNS:
        g = S.loc[(org, m)]
        print(f"  {org:6s} {m:16s} old {g.old_mse.mean():6.2f} +- {g.old_mse.std():.2f}   new {g.new_mse.mean():6.2f} +- {g.new_mse.std():.2f}")

print("\n4d) zones where the FL method beats Local (4-seed mean zone MSE), old -> fixed test data")
for org in ("bma", "openaq"):
    L = Z.loc[(org, "Local")]
    print(f"  {org:6s} " + "   ".join(f"{m}: {int((Z.loc[(org, m)].old_mse < L.old_mse).sum())}/50 -> "
                                       f"{int((Z.loc[(org, m)].new_mse < L.new_mse).sum())}/50" for m in list(RUNS)[1:]))
print("\nsaved ->", OUT / "eval_per_zone_seed.csv")
