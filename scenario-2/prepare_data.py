"""Raw per-station Excel files -> clean per-org (T,N,F) arrays + mask.

Usage: python prepare_data.py --root /path/to/data --org1 bma --org2 openaq --outdir ./prepared
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_FEATURES = ["PM2.5", "WS", "WD", "Temp", "RH", "BP"]
OUTPUT_FEATURES = ["PM2.5", "WS", "WD_sin", "WD_cos", "Temp", "RH", "BP"]
DATE_CANDIDATES = ["date"]
TIME_CANDIDATES = ["time"]
LAT_CANDIDATES = ["lat"]
LON_CANDIDATES = ["lon"]

MANUAL_NAME_ALIASES = {"huaikhawng": "huaikhwang"}

_LOG_LINES = []


def log(msg=""):
    print(msg)
    _LOG_LINES.append(str(msg))


def find_col(columns, candidates):
    lower_map = {c.lower().strip(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        for cand in candidates:
            if cand in col.lower():
                return col
    return None


def normalize_station_name(filename):
    name = filename.rsplit(".", 1)[0]
    name = re.sub(r"(?i)^fixed_", "", name)
    name = re.sub(r"(?i)(_CLEANED|_FIXED)$", "", name)
    name = re.sub(r"[\s_]+", "", name).lower()
    return name


def clean_one_file(filepath, stuck_hours=12):
    df = pd.read_csv(filepath) if filepath.suffix.lower() == ".csv" else pd.read_excel(filepath)
    date_col = find_col(df.columns, DATE_CANDIDATES)
    time_col = find_col(df.columns, TIME_CANDIDATES)
    if not (date_col and time_col):
        log(f"  [SKIP] {filepath.name}: no Date+Time columns")
        return None

    date_parsed = pd.to_datetime(df[date_col], errors="coerce").dt.normalize()
    time_str = df[time_col].astype(str).str.strip()
    hh = pd.to_numeric(time_str.str.split(":").str[0], errors="coerce")
    mm = pd.to_numeric(time_str.str.split(":").str[1], errors="coerce").fillna(0)
    df["_timestamp"] = date_parsed + pd.to_timedelta(hh, unit="h") + pd.to_timedelta(mm, unit="m")
    n_bad = int(df["_timestamp"].isna().sum())
    if n_bad:
        log(f"  {filepath.name}: dropping {n_bad} rows with unparseable timestamp")
        df = df[df["_timestamp"].notna()]

    # resolve duplicate-suffix columns like 'WS.1'
    for col in list(df.columns):
        if col in EXPECTED_FEATURES:
            continue
        if "." in col and col.rsplit(".", 1)[-1].isdigit():
            base = col.rsplit(".", 1)[0]
            if base in df.columns:
                if df[col].equals(df[base]):
                    df = df.drop(columns=[col])
                else:
                    df = df.drop(columns=[col])
                    log(f"  {filepath.name}: '{col}' conflicted with '{base}' -> dropped '{col}'")

    # cast expected features; MISSING feature -> NaN column (not omitted) so
    # every station always has all EXPECTED_FEATURES downstream
    feat_cols = {}
    for feat in EXPECTED_FEATURES:
        col = find_col(df.columns, [feat.lower()])
        if col is None:
            log(f"  [WARNING] {filepath.name}: missing feature '{feat}' -> filled with NaN")
            df[feat] = np.nan
            col = feat
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        feat_cols[feat] = col

    lat_col = find_col(df.columns, LAT_CANDIDATES)
    lon_col = find_col(df.columns, LON_CANDIDATES)
    canon_lat, canon_lon = None, None
    if lat_col and lon_col:
        has_coord = df[[lat_col, lon_col]].notna().all(axis=1)
        if has_coord.any():
            canon_lat, canon_lon = df.loc[has_coord, [lat_col, lon_col]].iloc[0]

    n_before = len(df)
    df = df.drop_duplicates(subset="_timestamp", keep="first")
    if n_before - len(df):
        log(f"  {filepath.name}: dropped {n_before - len(df)} duplicate-timestamp row(s)")

    # flag stuck/flatlined PM2.5: same value >=stuck_hours consecutive hours -> NaN
    # stuck_hours <= 0 disables this filter entirely
    n_stuck_rows = 0
    if stuck_hours > 0:
        pm_col = feat_cols["PM2.5"]
        df = df.sort_values("_timestamp")
        vals = df[pm_col]
        run_id = (~vals.eq(vals.shift())).cumsum()
        run_len = vals.groupby(run_id).transform("size")
        stuck = vals.notna() & (run_len >= stuck_hours)
        n_stuck_rows = int(stuck.sum())
        if n_stuck_rows:
            log(f"  {filepath.name}: {n_stuck_rows} PM2.5 rows stuck >={stuck_hours}h -> set to NaN")
            df.loc[stuck, pm_col] = np.nan
    else:
        df = df.sort_values("_timestamp")

    df = df.set_index("_timestamp")[[feat_cols[f] for f in EXPECTED_FEATURES]]
    df.columns = EXPECTED_FEATURES

    wd_rad = np.deg2rad(df["WD"].astype(float))
    wd_pos = df.columns.get_loc("WD")
    df = df.drop(columns=["WD"])
    df.insert(wd_pos, "WD_cos", np.cos(wd_rad))
    df.insert(wd_pos, "WD_sin", np.sin(wd_rad))

    station_key = normalize_station_name(filepath.name)
    station_key = MANUAL_NAME_ALIASES.get(station_key, station_key)
    return station_key, df, canon_lat, canon_lon, n_stuck_rows


def process_org(folder, org_name, stuck_hours=12):
    folder = Path(folder)
    files = sorted(list(folder.glob("*.csv")) + list(folder.glob("*.xlsx")) + list(folder.glob("*.xls")))
    files = [f for f in files if not f.name.startswith("~$")]
    log(f"\n{org_name}: {len(files)} files")

    station_series, station_meta = {}, {}
    total_stuck, total_rows = 0, 0
    for f in files:
        result = clean_one_file(f, stuck_hours=stuck_hours)
        if result is None:
            continue
        key, df, lat, lon, n_stuck = result
        if key in station_series:
            log(f"  [WARNING] duplicate station key '{key}' from {f.name} -- overwriting")
        station_series[key] = df
        station_meta[key] = {"file": f.name, "lat": lat, "lon": lon}
        total_stuck += n_stuck
        total_rows += len(df)

    pct = 100 * total_stuck / total_rows if total_rows else 0.0
    log(f"{org_name}: stuck-value filter (>={stuck_hours}h, 0=disabled) removed "
        f"{total_stuck}/{total_rows} PM2.5 rows ({pct:.2f}%)")
    return station_series, station_meta


def build_org_array(station_series, station_meta, org_name):
    all_min = min(df.index.min() for df in station_series.values())
    all_max = max(df.index.max() for df in station_series.values())
    full_index = pd.date_range(all_min, all_max, freq="h")
    log(f"{org_name}: common hourly timeline {all_min} -> {all_max} ({len(full_index)} steps)")

    stations = sorted(station_series.keys())
    data = np.full((len(full_index), len(stations), len(OUTPUT_FEATURES)), np.nan, dtype=np.float32)
    for i, key in enumerate(stations):
        df = station_series[key].reindex(full_index).reindex(columns=OUTPUT_FEATURES)
        data[:, i, :] = df.values

    mask = ~np.isnan(data)
    log(f"{org_name}: overall missing rate: {100 * (~mask).sum() / mask.size:.2f}%")
    return {"data": data, "mask": mask, "timestamps": full_index,
            "stations": stations, "features": OUTPUT_FEATURES, "meta": station_meta}


def save_org(result, org_name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"station": s, "lat": result["meta"][s]["lat"], "lon": result["meta"][s]["lon"],
         "source_file": result["meta"][s]["file"]} for s in result["stations"]
    ]).to_csv(outdir / f"{org_name}_stations.csv", index=False)
    pd.Series(result["timestamps"]).to_csv(outdir / f"{org_name}_timestamps.csv", index=False)
    np.savez_compressed(
        outdir / f"{org_name}_data.npz",
        data=result["data"], mask=result["mask"],
        stations=np.array(result["stations"]), features=np.array(result["features"]),
    )
    log(f"Saved {org_name} -> {outdir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--org1", default="bma")
    p.add_argument("--org2", default="openaq")
    p.add_argument("--outdir", default="./prepared")
    p.add_argument("--stuck_hours", type=int, default=12,
                    help="Flag PM2.5 as stuck/flatlined if the same value repeats for "
                         ">= this many consecutive hours (set to NaN). 0 disables the filter.")
    args = p.parse_args()

    root = Path(args.root)
    for org in (args.org1, args.org2):
        series, meta = process_org(root / org, org, stuck_hours=args.stuck_hours)
        result = build_org_array(series, meta, org)
        save_org(result, org, args.outdir)

    log_path = Path(args.outdir) / "prep_log.txt"
    log_path.write_text("\n".join(_LOG_LINES), encoding="utf-8")
    print(f"\nLog saved to {log_path.resolve()}")


if __name__ == "__main__":
    main()
