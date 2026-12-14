"""SC4 new: GROUP-level forecast, same design as SC3 new, but the partner groups are ranked by DISTANCE between the
groups' centroid zones (nearest first) instead of by PM2.5 correlation. No concatenation of zones: averaging.
For client k and group j (j = 1..6):
  own input  : the 7 features (PM2.5, WS, WD_sin, WD_cos, Temp, RH, BP) averaged over the zones of group j
  target     : group j's average PM2.5 (1 h / 6 h / 24 h ahead)
  extra input: ONE feature = the average PM2.5 of the m NEAREST other groups (m = 1..5; with m > 1 the m groups'
               average series are averaged, each group weighted equally). m = 6: ALL six groups, group j's own
               included (= the city-wide average; identical input to SC3 new m = 6).
  distance   : between the centroid zones of the two groups (scenario-4 SC4 table, data/sc4_centroid_zones.csv:
               centroid of a group = mean position of its zones, zone position = mean of its BMA and OpenAQ station
               coordinates, centroid zone = the zone nearest that centroid). Great-circle km. Same ranking for both
               clients (geography, not data). The nearest group (m = 1) is the SC4 nearest group.
Data = the prepared zone data used by SC2 / SC3 / SC4 (PM2.5 stuck >= 12 h set to NaN; same train / test split), via
the zone windows data/base/windowed{,_h6,_h24}. An average uses the zones (groups) observed at that hour and is masked
only when none is observed. Checks: group targets recomputed from data/prepared; distances reproduce the SC4 table;
group own data identical to SC3 new (when ../sc3_new is next to this folder). No training.

    cd sc4_new && python3 -u build_sc4_new.py 2>&1 | tee build_sc4_new.log
-> data/group/prepared/{org}_stations.csv (6 groups), matched_groups.csv
   data/group/windowed{,_h6,_h24}/   group own 7 features (no extra input)
   data/group/sc4_m{1..6}{,_h6,_h24}/ own 7 + average PM2.5 of the m nearest groups (+ zone_sets.json, partners_*.txt)
   group_distance_km.csv, group_distance_ranking.csv
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ZW = {1: HERE / "data/base/windowed", 6: HERE / "data/base/windowed_h6", 24: HERE / "data/base/windowed_h24"}
OUT = HERE / "data/group"
ORGS = ("bma", "openaq")
G = pd.read_csv(HERE / "groups.csv").set_index("zone").group.astype(str)
GROUPS = sorted(G.unique())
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
    idx = {n: i for i, n in enumerate(names)}
    out = [masked_mean(A, M, [idx[z] for z in G.index[G == g]]) for g in GROUPS]
    return np.stack([o[0] for o in out], 2), np.stack([o[1] for o in out], 2)


def km(a1, o1, a2, o2):
    a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2))
    return 6371 * 2 * np.arcsin(np.sqrt(np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2))


# ---- distance ranking (centroid zone to centroid zone)
c = sum(pd.read_csv(HERE / "data/prepared" / f"{o}_stations.csv").set_index("station")[["lat", "lon"]] for o in ORGS) / 2
t = pd.read_csv(HERE / "data/sc4_centroid_zones.csv").set_index("group")
D = pd.DataFrame({h: {g: km(*c.loc[t.centroid_zone[g]], *c.loc[t.centroid_zone[h]]) for g in GROUPS} for h in GROUPS})
D = D.loc[GROUPS, GROUPS]
D.round(2).to_csv(HERE / "group_distance_km.csv")
rank, rows = {}, []
for g in GROUPS:
    r = D.loc[g].drop(g).sort_values()
    rank[g] = list(r.index)
    assert r.index[0] == t.nearest_group[g] and abs(r.iloc[0] - t.nearest_km[g]) < 0.01, (g, "nearest differs from SC4 table")
    rows += [{"group": g, "rank": k + 1, "other_group": h, "distance_km": round(v, 2), "centroid_zone": t.centroid_zone[g],
              "other_centroid_zone": t.centroid_zone[h]} for k, (h, v) in enumerate(r.items())]
pd.DataFrame(rows).to_csv(HERE / "group_distance_ranking.csv", index=False)
print("distance between centroid zones (km):"); print(D.round(2).to_string())
print("\nranking (nearest first), same for BMA and OpenAQ; rank 1 = the SC4 nearest group (checked):")
for g in GROUPS:
    print(f"  {g:18s} " + " > ".join(f"{h} {D.loc[g, h]:.1f}" for h in rank[g]))
print()

# ---- group station list + matched file (same 6 groups, same order, both clients)
(OUT / "prepared").mkdir(parents=True, exist_ok=True)
for org in ORGS:
    pd.DataFrame({"station": [SLUG[g] for g in GROUPS], "group": GROUPS,
                  "n_zones": [int((G == g).sum()) for g in GROUPS]}).to_csv(OUT / "prepared" / f"{org}_stations.csv", index=False)
pd.DataFrame({"station": [SLUG[g] for g in GROUPS], "bma_index": range(6), "openaq_index": range(6)}).to_csv(
    HERE / "matched_groups.csv", index=False)

# ---- windows
sc3 = HERE.parent / "sc3_new" / "data" / "group"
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
            if (sc3 / f"windowed{sfx}" / f"{org}_{split}.npz").exists():          # same group data as SC3 new
                r = np.load(sc3 / f"windowed{sfx}" / f"{org}_{split}.npz")
                assert all(np.array_equal(a, r[k]) for a, k in ((Xg, "X"), (Mg, "X_mask"), (Yg, "Y"), (YMg, "Y_mask"))), \
                    "group data differs from SC3 new"
                same3 = "identical to SC3 new"
            else:
                same3 = "SC3 new not found, not compared"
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
                    assert np.abs(Yg[ok, 0, gi, 0] - ref[ok]).max() < 1e-3 and (ok == ~np.isnan(v).all(1)).all(), (org, g)
                print(f"check {org}: 1 h test group targets = group mean of the prepared zone PM2.5 (6 groups) OK")
            for m in M_LIST:
                pg = {a: (GROUPS if m == 6 else rank[a][:m]) for a in GROUPS}       # m 6: all six, own included
                part = [[GROUPS.index(b) for b in pg[a]] for a in GROUPS]
                ex = np.zeros(Xg.shape[:3] + (1,), np.float32); exm = np.zeros(Xg.shape[:3] + (1,), bool)
                for gi, pi in enumerate(part):
                    assert (gi in pi) == (m == 6)
                    ex[:, :, gi, :], exm[:, :, gi, :] = masked_mean(Xg[..., :1], Mg[..., :1], pi)
                o = OUT / f"sc4_m{m}{sfx}"; o.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(o / f"{org}_{split}.npz", X=np.concatenate([Xg, ex], -1),
                                    X_mask=np.concatenate([Mg, exm], -1), Y=Yg, Y_mask=YMg, target_time=d["target_time"])
                if split == "test":
                    zs = json.loads((o / "zone_sets.json").read_text()) if (o / "zone_sets.json").exists() else {}
                    zs[org] = {SLUG[a]: [SLUG[b] for b in pg[a]] for a in GROUPS}
                    (o / "zone_sets.json").write_text(json.dumps(zs, indent=1))
                    (o / f"partners_{org}.txt").write_text("".join(f"{a}: {', '.join(pg[a])}\n" for a in GROUPS))
            print(f"{H:>2d} h {org}/{split}: group X {Xg.shape} ({same3}), own observed {Mg.mean()*100:.1f}%, target observed "
                  f"{YMg.mean()*100:.1f}% -> windowed{sfx}, sc4_m{','.join(map(str, M_LIST))}{sfx}", flush=True)
print("done")
