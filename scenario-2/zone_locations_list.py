"""Coordinates of every matched zone, read from the current raw files in data/ (BMA and OpenAQ), per period:
training (1 Sep 2024 - 31 Mar 2025) and test (1 Jan - 31 Mar 2026). For each file and period the most frequent
(lat, lon) pair is reported, with the number of distinct pairs (more than one = the location changed within the period).
Distance = haversine BMA -> OpenAQ. File per zone = source_file of sc2_fixed_test/prepared/*_stations.csv.

    python3 -u zone_locations_list.py 2>&1 | tee sc2_fixed_test/zone_locations_bma_openaq.log
"""
import math
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PERIODS = {"train": ("2024-09-01", "2025-04-01"), "test": ("2026-01-01", "2026-04-01")}


def col(df, *names):
    low = {c.lower().strip(): c for c in df.columns}
    return next(low[n] for n in names if n in low)


def coords(path):
    d = pd.read_excel(path)
    date = d[col(d, "date")].map(lambda x: x.strftime("%Y-%m-%d") if hasattr(x, "strftime") else str(x)[:10])
    t = pd.to_datetime(date, errors="coerce")
    la, lo = col(d, "lat", "latitude"), col(d, "lon", "lng", "longitude")
    out = {}
    for p, (a, b) in PERIODS.items():
        s = d[(t >= a) & (t < b)][[la, lo]].dropna()
        if len(s):
            vc = s.round(6).value_counts()
            out[p] = (*vc.index[0], len(vc))
        else:
            out[p] = (None, None, 0)
    return out


def km(a, b, c, d):
    if None in (a, b, c, d):
        return None
    p = math.pi / 180
    h = math.sin((c - a) * p / 2) ** 2 + math.cos(a * p) * math.cos(c * p) * math.sin((d - b) * p / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


S = {o: pd.read_csv(HERE / "sc2_fixed_test" / "prepared" / f"{o}_stations.csv").set_index("station") for o in ("bma", "openaq")}
rows = []
for z in S["bma"].index:
    fb = DATA / "bma" / S["bma"].loc[z, "source_file"]
    fo = DATA / "openaq " / S["openaq"].loc[z, "source_file"].replace(".csv", ".xlsx")
    B, O = coords(fb), coords(fo)
    r = {"zone": z, "bma_file": fb.name, "openaq_file": fo.name}
    for p in PERIODS:
        r[f"bma_{p}_lat"], r[f"bma_{p}_lon"], r[f"bma_{p}_n_locations"] = B[p]
        r[f"openaq_{p}_lat"], r[f"openaq_{p}_lon"], r[f"openaq_{p}_n_locations"] = O[p]
        r[f"dist_{p}_km"] = km(B[p][0], B[p][1], O[p][0], O[p][1])
    rows.append(r)
    print(f"  {z:18s} train {r['dist_train_km'] if r['dist_train_km'] is None else round(r['dist_train_km'], 2):>6} km | "
          f"test {r['dist_test_km'] if r['dist_test_km'] is None else round(r['dist_test_km'], 2):>6} km", flush=True)
R = pd.DataFrame(rows)
out = HERE / "sc2_fixed_test" / "zone_locations_bma_openaq.csv"
R.round({c: 6 for c in R.columns if c.endswith(("lat", "lon"))}).round({c: 3 for c in R.columns if c.endswith("km")}).to_csv(out, index=False)
for p in PERIODS:
    d = R[f"dist_{p}_km"].dropna()
    print(f"\n{p}: zones within 2 km {int((d <= 2).sum())}/{len(d)}, median {d.median():.2f} km, max {d.max():.2f} km")
moved = R[(R.openaq_train_lat.round(4) != R.openaq_test_lat.round(4)) | (R.openaq_train_lon.round(4) != R.openaq_test_lon.round(4))].zone.tolist()
print("OpenAQ location differs between training and test:", ", ".join(moved) or "none")
print("saved ->", out)
