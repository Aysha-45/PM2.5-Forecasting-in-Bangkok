"""SC3 new: GROUP-level forecast. The 6 district groups (data/<group>/{bma,openaq}/*.xlsx) are the forecasting units
(j = 1..6), not the 50 zones. For client k and group j:
  own input  : the 7 features (PM2.5, WS, WD_sin, WD_cos, Temp, RH, BP) averaged over the zones of group j
  target     : group j's average PM2.5 (1 h / 6 h / 24 h ahead)
  extra input: ONE feature = the average PM2.5 of the m most-correlated OTHER groups Z_k^m(j) (m = 1..5; with m > 1
               the m groups' average series are averaged, each group weighted equally). m = 6: ALL six groups,
               group j's own included = the city-wide average of the 6 group averages (no ranking needed).
  ranking    : the heatmap "Mean PM2.5 Pearson correlation within and between the six district groups" -- mean Pearson
               over all zone pairs of the two groups, from data/corr/{org}_pearson_corr.csv (= scenario-3/sc3_corr,
               client k's own training period 2024-09-01 .. 2025-03-31 only). Per client, so BMA and OpenAQ can differ.
Data = the prepared zone data used by SC2 / SC3 / SC4 (PM2.5 stuck >= 12 h set to NaN; same train / test split), via
the zone windows data/base/windowed{,_h6,_h24}. An average uses the zones (groups) observed at that hour and is masked
only when none is observed. Check: the group targets are recomputed directly from data/prepared and must match.
No training.

    cd sc3_new && python3 -u build_sc3_new.py 2>&1 | tee build_sc3_new.log          # m 1..6
    python3 -u build_sc3_new.py --m 6 2>&1 | tee build_sc3_new_m6.log                # one m only
-> data/group/prepared/{org}_stations.csv (6 groups), matched_groups.csv
   data/group/windowed{,_h6,_h24}/   group own 7 features (no extra input)
   data/group/sc3_m{1..6}{,_h6,_h24}/ own 7 + average PM2.5 of the m most-correlated groups (+ zone_sets.json, partners.txt)
   group_corr_ranking.csv, group_corr_{bma,openaq}.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ZW = {1: HERE / "data/base/windowed", 6: HERE / "data/base/windowed_h6", 24: HERE / "data/base/windowed_h24"}
OUT = HERE / "data/group"
ORGS = ("bma", "openaq")
G = pd.read_csv(HERE / "groups.csv").set_index("zone").group.astype(str)
GROUPS = sorted(G.unique())                       # Central, Eastern, Northern Bangkok, Northern Thonburi, Southern ...
SLUG = {g: g.lower().replace(" ", "_") for g in GROUPS}
assert len(G) == 50 and len(GROUPS) == 6
_p = argparse.ArgumentParser(); _p.add_argument("--m", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6], choices=range(1, 7))
M_LIST = _p.parse_args().m


def masked_mean(X, M, idx):
    """X, M: (n, T, N, F). Mean over axis-2 indices idx of the observed values -> (n, T, F) + mask (= SC3's)."""
    x, mk = X[:, :, idx, :], M[:, :, idx, :]
    cnt = mk.sum(axis=2)
    s = np.where(mk, x, 0.0).sum(axis=2)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0).astype(np.float32), cnt > 0


def to_groups(A, M, names):
    """zone axis (50) -> group axis (6, order GROUPS)"""
    idx = {n: i for i, n in enumerate(names)}
    out = [masked_mean(A, M, [idx[z] for z in G.index[G == g]]) for g in GROUPS]
    return np.stack([o[0] for o in out], 2), np.stack([o[1] for o in out], 2)


# ---- ranking (heatmap values, exact)
rank, rows = {}, []
for org in ORGS:
    C = pd.read_csv(HERE / f"data/corr/{org}_pearson_corr.csv", index_col=0)
    T = pd.DataFrame([[np.nanmean(C.loc[G.index[G == a], G.index[G == b]].values.astype(float)
                                  [~np.eye((G == a).sum(), dtype=bool)] if a == b else
                                  C.loc[G.index[G == a], G.index[G == b]].values.astype(float)) for b in GROUPS]
                      for a in GROUPS], index=GROUPS, columns=GROUPS)
    T.round(4).to_csv(HERE / f"group_corr_{org}.csv")
    rank[org] = {}
    for a in GROUPS:
        r = T.loc[a].drop(a).sort_values(ascending=False)
        rank[org][a] = list(r.index)
        rows += [{"client": org, "group": a, "rank": k + 1, "other_group": b, "mean_pearson_train": round(c, 4)}
                 for k, (b, c) in enumerate(r.items())]
R = pd.DataFrame(rows)
R.to_csv(HERE / "group_corr_ranking.csv", index=False)
print(R.pivot_table(index=["client", "group"], columns="rank", values="other_group", aggfunc="first").to_string(), "\n")

# ---- group station list + matched file (same 6 groups, same order, both clients)
(OUT / "prepared").mkdir(parents=True, exist_ok=True)
for org in ORGS:
    pd.DataFrame({"station": [SLUG[g] for g in GROUPS], "group": GROUPS,
                  "n_zones": [int((G == g).sum()) for g in GROUPS]}).to_csv(OUT / "prepared" / f"{org}_stations.csv", index=False)
pd.DataFrame({"station": [SLUG[g] for g in GROUPS], "bma_index": range(6), "openaq_index": range(6)}).to_csv(
    HERE / "matched_groups.csv", index=False)

# ---- windows
for H in (1, 6, 24):
    sfx = "" if H == 1 else f"_h{H}"
    for org in ORGS:
        names = pd.read_csv(HERE / "data/prepared" / f"{org}_stations.csv")["station"].astype(str).tolist()
        assert len(names) == 50 and set(names) == set(G.index)
        for split in ("train", "test"):
            d = np.load(ZW[H] / f"{org}_{split}.npz", allow_pickle=True)
            X, M = d["X"], d["X_mask"].astype(bool)
            Y, YM = d["Y"], d["Y_mask"].astype(bool)
            assert X.shape[2] == 50 and X.shape[3] == 7
            Xg, Mg = to_groups(X, M, names)                    # (n, 24, 6, 7)
            Yg, YMg = to_groups(Y, YM, names)                  # (n, H, 6, 1)
            o = OUT / f"windowed{sfx}"; o.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(o / f"{org}_{split}.npz", X=Xg, X_mask=Mg, Y=Yg, Y_mask=YMg, target_time=d["target_time"])
            if H == 1 and split == "test":                    # check: group target straight from the prepared data
                p = np.load(HERE / "data/prepared" / f"{org}_data.npz", allow_pickle=True)
                ts = pd.to_datetime(pd.read_csv(HERE / "data/prepared" / f"{org}_timestamps.csv").iloc[:, 0])
                row = pd.Series(np.arange(len(ts)), index=ts).loc[pd.to_datetime(d["target_time"])].values
                f = list(p["features"]).index("PM2.5"); st = list(p["stations"])
                for gi, g in enumerate(GROUPS):
                    zi = [st.index(z) for z in G.index[G == g]]
                    v = np.where(p["mask"][row][:, zi, f], p["data"][row][:, zi, f], np.nan)
                    ref = np.nanmean(np.where(np.isnan(v).all(1, keepdims=True), 0, v), 1)
                    ok = YMg[:, 0, gi, 0]
                    dx = np.abs(Yg[ok, 0, gi, 0] - ref[ok]).max()
                    assert dx < 1e-3 and (ok == ~np.isnan(v).all(1)).all(), (org, g, dx)
                print(f"check {org}: 1 h test group targets = group mean of the prepared zone PM2.5 (6 groups) OK")
            for m in M_LIST:
                pg = {a: (GROUPS if m == 6 else rank[org][a][:m]) for a in GROUPS}     # m 6: all six, own included
                part = [[GROUPS.index(b) for b in pg[a]] for a in GROUPS]
                ex = np.zeros(Xg.shape[:3] + (1,), np.float32); exm = np.zeros(Xg.shape[:3] + (1,), bool)
                for gi, pi in enumerate(part):
                    assert (gi in pi) == (m == 6)
                    ex[:, :, gi, :], exm[:, :, gi, :] = masked_mean(Xg[..., :1], Mg[..., :1], pi)
                o = OUT / f"sc3_m{m}{sfx}"; o.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(o / f"{org}_{split}.npz", X=np.concatenate([Xg, ex], -1),
                                    X_mask=np.concatenate([Mg, exm], -1), Y=Yg, Y_mask=YMg, target_time=d["target_time"])
                if split == "test":
                    zs = json.loads((o / "zone_sets.json").read_text()) if (o / "zone_sets.json").exists() else {}
                    zs[org] = {SLUG[a]: [SLUG[b] for b in pg[a]] for a in GROUPS}
                    (o / "zone_sets.json").write_text(json.dumps(zs, indent=1))
                    (o / f"partners_{org}.txt").write_text("".join(
                        f"{a}: {', '.join(pg[a])}\n" for a in GROUPS))
            print(f"{H:>2d} h {org}/{split}: group X {Xg.shape}, own observed {Mg.mean()*100:.1f}%, "
                  f"target observed {YMg.mean()*100:.1f}%  -> windowed{sfx}, sc3_m{','.join(map(str, M_LIST))}{sfx}",
                  flush=True)
print("done")
