import requests
import time
import csv
import os
import math
import sys
from datetime import datetime, timezone, timedelta
from collections import defaultdict

API_KEY = os.environ.get("OPENAQ_API_KEY")  # set in your shell: export OPENAQ_API_KEY=...
if not API_KEY:
    raise SystemExit("Set the OPENAQ_API_KEY environment variable first.")
HEADERS = {"X-API-Key": API_KEY, "Accept": "application/json"}
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # project folder (code in scenario-1/)
OUT_DIR = os.path.join(SCRIPT_DIR, "api_openaq")

STATIONS = [
    # "location_id": take only that OpenAQ location, never a nearer or fallback one (same location for train and test)
    # {"name": "dindaeng", "lat": 13.76252, "lon": 100.5502, "location_id": 225673},               # 'National Housing Authority Dindaeng' (Air4Thai) (done)
    # {"name": "dindaeng_district", "lat": 13.7619223, "lon": 100.558606, "location_id": 225641},  # 'Din Dang, Bangkok' (Air4Thai) (done)
    # {"name": "dindaeng_savvi", "lat": 13.778406648867100, "lon": 100.54654472577100, "location_id": 1894642},  # 'Savvi Condominium Phahol-Ari' (Clarity) (done)
    # {"name": "nongchok", "lat": 13.85536, "lon": 100.8627, "location_id": 368401},               # 'Nong Chok Park' (Air4Thai) (done)
    # {"name": "khlongsan", "lat": 13.719700, "lon": 100.508800, "location_id": 225640},           # 'Library under King Taksin Bridge' (Air4Thai) (done)
    # {"name": "samphanthawong", "lat": 13.731548, "lon": 100.513913, "location_id": 225624},      # 'Odeon Circus' (Air4Thai) (done)
    # {"name": "chatuchak", "lat": 13.840144, "lon": 100.575456, "location_id": 1235990},          # 'Kasetsart university' (AirGradient) (done)
    # {"name": "khlongsamwa", "lat": 13.860339, "lon": 100.704923, "location_id": 4993065},        # 'DPSW Production' (AirGradient) (done)
    {"name": "nongkhaem", "lat": 13.705761, "lon": 100.342292, "location_id": 2167},            # 'Highway District' (Air4Thai)
]

SEARCH_RADIUS_M = 5000  # Fixed 5 km radius — nearest station will be selected
# python3 -u download_openaq_v3.py train|test   (default test)
# Bangkok time (UTC+7) written in UTC: train 1 Sep 2024 00:00 → 1 Apr 2025 00:00, test 1 Jan 2026 00:00 → 1 Apr 2026 00:00
PERIODS = {
    "train": (datetime(2024,  8, 31, 17, tzinfo=timezone.utc), datetime(2025, 3, 31, 17, tzinfo=timezone.utc),
              "sep2024_mar2025", "1 Sep 2024 – 31 Mar 2025"),
    "test":  (datetime(2025, 12, 31, 17, tzinfo=timezone.utc), datetime(2026, 3, 31, 17, tzinfo=timezone.utc),
              "jan_mar2026", "1 Jan – 31 Mar 2026"),
}
PERIOD = sys.argv[1] if len(sys.argv) > 1 else "test"
PERIOD_START, PERIOD_END, PERIOD_TAG, PERIOD_LABEL = PERIODS[PERIOD]
START_STR      = PERIOD_START.strftime("%Y-%m-%dT%H:%M:%SZ")
END_STR        = PERIOD_END.strftime("%Y-%m-%dT%H:%M:%SZ")
EXPECTED_HOURS = int((PERIOD_END - PERIOD_START).total_seconds() // 3600)  # train 5088, test 2160

# 3-day chunks
CHUNKS = []
cursor = PERIOD_START
while cursor < PERIOD_END:
    chunk_end = min(cursor + timedelta(days=3), PERIOD_END)
    CHUNKS.append((
        cursor.strftime("%Y-%m-%dT%H:%M:%SZ"),
        chunk_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
    ))
    cursor = chunk_end


# ── Helpers ────────────────────────────────────────────────────────────────────
def haversine_m(lat1, lon1, lat2, lon2):
    R = 6_371_000
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2 +
         math.cos(lat1 * p) * math.cos(lat2 * p) *
         math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def api_get(url, params, retries=3):
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
        except requests.exceptions.RequestException as e:
            print(f"    [request error] {e} — retrying...")
            time.sleep(10)
            continue
        if resp.status_code == 429:
            print("    [rate limited] waiting 60s...")
            time.sleep(60)
            continue
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            print(f"    [HTTP {resp.status_code}] {resp.text[:200]}")
            return None
        return resp.json()
    return None


def fetch_raw_measurements(sensor_id, date_from, date_to):
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/measurements"
    all_results = []
    page = 1

    while True:
        data = api_get(url, {
            "datetime_from": date_from,
            "datetime_to":   date_to,
            "limit":         1000,
            "page":          page,
        })
        if not data:
            break

        results = data.get("results", [])
        if not results:
            break

        valid = []
        for r in results:
            utc_str = (r.get("period", {}).get("datetimeFrom", {}).get("utc") or
                       r.get("date", {}).get("utc") or "")
            if not utc_str:
                continue
            try:
                dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
                if PERIOD_START <= dt < PERIOD_END:
                    valid.append(r)
            except Exception:
                continue

        all_results.extend(valid)

        found_raw = str(data.get("meta", {}).get("found", 0))
        try:
            found = int(found_raw.replace(">", "").strip())
        except ValueError:
            found = 0

        if len(results) < 1000 or len(all_results) >= found:
            break
        page += 1
        time.sleep(0.3)

    return all_results


def aggregate_to_hourly(raw_measurements):
    buckets = defaultdict(list)

    for m in raw_measurements:
        utc_str = (m.get("period", {}).get("datetimeFrom", {}).get("utc") or
                   m.get("date", {}).get("utc") or "")
        local_str = (m.get("period", {}).get("datetimeFrom", {}).get("local") or
                     m.get("date", {}).get("local") or "")
        val = m.get("value")

        if not utc_str or val is None:
            continue

        try:
            dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
            hour_key = dt.replace(minute=0, second=0, microsecond=0)
            buckets[hour_key].append((float(val), local_str))
        except Exception:
            continue

    rows = []
    for hour_dt in sorted(buckets):
        vals_locals = buckets[hour_dt]
        avg   = sum(v for v, _ in vals_locals) / len(vals_locals)
        local = vals_locals[0][1]

        if local:
            try:
                local_dt = datetime.fromisoformat(local.replace("Z", "+00:00"))
                local_hour = local_dt.replace(minute=0, second=0, microsecond=0)
                local = local_hour.isoformat()
            except Exception:
                pass

        rows.append({
            "datetime_utc":   hour_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datetime_local": local,
            "value":          round(avg, 4),
            "n_raw":          len(vals_locals),
        })

    return rows


def fetch_all_period(sensor_id):
    all_raw = []
    for date_from, date_to in CHUNKS:
        print(f"      chunk {date_from[:10]} → {date_to[:10]}", end="", flush=True)
        raw = fetch_raw_measurements(sensor_id, date_from, date_to)
        all_raw.extend(raw)
        print(f"  → {len(raw)} raw readings")
        time.sleep(0.4)

    print(f"      Total raw: {len(all_raw)} measurements")
    hourly = aggregate_to_hourly(all_raw)
    print(f"      Aggregated: {len(hourly)} hourly rows")
    return hourly


def coverage_report(hourly_rows):
    times = set()
    for r in hourly_rows:
        try:
            dt = datetime.fromisoformat(r["datetime_utc"].replace("Z", "+00:00"))
            times.add(dt)
        except Exception:
            continue

    pct = round(len(times) / EXPECTED_HOURS * 100, 1)
    print(f"      Coverage: {len(times)}/{EXPECTED_HOURS} hours ({pct}%)")
    if pct < 90:
        print(f"      ⚠  WARNING: Less than 90% coverage.")

    all_hours = {PERIOD_START + timedelta(hours=h) for h in range(EXPECTED_HOURS)}
    missing   = sorted(all_hours - times)
    if missing:
        print(f"      Missing hours ({len(missing)}):")
        for mh in missing[:10]:
            print(f"        {mh.strftime('%Y-%m-%dT%H:%M:%SZ')}")
        if len(missing) > 10:
            print(f"        ... and {len(missing) - 10} more")


def get_sensor_date_range(sensor_id):
    data = api_get(f"https://api.openaq.org/v3/sensors/{sensor_id}", {})
    if not data:
        return None, None
    results = data.get("results", [])
    if not results:
        return None, None
    s = results[0]
    return (
        s.get("datetimeFirst", {}).get("utc"),
        s.get("datetimeLast",  {}).get("utc"),
    )


def probe_sensor_data(sensor_id):
    print(f"      [probe] sensor {sensor_id}...", end="", flush=True)
    first_dt, last_dt = get_sensor_date_range(sensor_id)
    if first_dt and first_dt >= END_STR:
        print(f" ⛔ installed after the period ({first_dt})")
        return False
    if last_dt and last_dt < START_STR:
        print(f" ⛔ stopped before the period ({last_dt})")
        return False

    # any reading in the whole period counts (a sensor may start mid-period)
    data = api_get(
        f"https://api.openaq.org/v3/sensors/{sensor_id}/measurements",
        {"datetime_from": START_STR, "datetime_to": END_STR, "limit": 5},
    )
    if not data:
        print(" ⚠ API error")
        return False

    results = data.get("results", [])
    valid = []
    for r in results:
        utc_str = (r.get("period", {}).get("datetimeFrom", {}).get("utc") or
                   r.get("date", {}).get("utc") or "")
        try:
            dt = datetime.fromisoformat(utc_str.replace("Z", "+00:00"))
            if PERIOD_START <= dt < PERIOD_END:
                valid.append(r)
        except Exception:
            continue

    if not valid:
        print(f" ⚠ no {PERIOD_LABEL} data (API returned {len(results)} out-of-range rows)")
        return False

    print(f" ✔ confirmed {PERIOD_LABEL} data (active: {first_dt} → {last_dt})")
    return True


def find_nearest_location(slat, slon, only_id=None):
    """
    Search within a fixed 5 km radius and return only the single nearest
    location with a PM2.5 sensor that has data in the period (only location
    only_id, when given).  Returns (candidate_dict, None) or (None, reason_string).
    """
    print(f"  Searching within {SEARCH_RADIUS_M/1000:.0f} km...")

    data = api_get(
        "https://api.openaq.org/v3/locations",
        {"coordinates": f"{slat},{slon}", "radius": SEARCH_RADIUS_M, "parameters_id": 2, "limit": 1000},
    )
    if not data:
        return None, "API error during location search"

    candidates = []
    for loc in data.get("results", []):
        coords = loc.get("coordinates", {})
        if coords.get("latitude") is None:
            continue
        dist = haversine_m(slat, slon, coords["latitude"], coords["longitude"])
        candidates.append({
            "location_id":    loc["id"],
            "location_name":  loc.get("name", "Unknown"),
            "provider":       (loc.get("provider") or {}).get("name", ""),
            "is_monitor":     loc.get("isMonitor"),
            "dist_m":         dist,
            "lat":            coords["latitude"],
            "lon":            coords["longitude"],
            "datetime_first": (loc.get("datetimeFirst") or {}).get("utc", ""),
            "sensors": [
                {
                    "sensor_id":   s["id"],
                    "param_name":  s.get("parameter", {}).get("name", "unknown"),
                    "param_units": s.get("parameter", {}).get("units", ""),
                }
                for s in loc.get("sensors", [])
            ],
        })

    # Sort by distance — nearest first
    candidates.sort(key=lambda x: x["dist_m"])
    if only_id is not None:
        candidates = [c for c in candidates if c["location_id"] == only_id]
        if not candidates:
            return None, f"location {only_id} not found within {SEARCH_RADIUS_M/1000:.0f} km"

    if not candidates:
        return None, f"no PM2.5 locations within {SEARCH_RADIUS_M/1000:.0f} km"

    print(f"  Found {len(candidates)} candidate(s) within {SEARCH_RADIUS_M/1000:.0f} km:")
    for c in candidates[:5]:
        print(f"    {c['dist_m']:.0f} m — '{c['location_name']}' ({c['provider']}, first: {c['datetime_first'] or 'unknown'})")

    # Walk candidates nearest→furthest; pick the first whose PM2.5 sensor has data in the period
    for cand in candidates:
        pm25 = [s for s in cand["sensors"] if s["param_name"] == "pm25"]
        if not pm25:
            continue
        if cand["datetime_first"] and cand["datetime_first"] >= END_STR:
            print(f"  Skipping '{cand['location_name']}' — started {cand['datetime_first']}")
            continue
        if any(probe_sensor_data(s["sensor_id"]) for s in pm25):
            return cand, None

    return None, f"no confirmed {PERIOD_LABEL} PM2.5 data within 5 km"


# ── MAIN ───────────────────────────────────────────────────────────────────────
print("=" * 65)
print(f"OpenAQ v3 — {PERIOD} ({PERIOD_LABEL}) hourly PM2.5 fetch")
print("=" * 65)
print(f"Strategy : raw /measurements → aggregate to hourly")
print(f"Period   : {START_STR} → {END_STR} UTC ({PERIOD_LABEL}, Bangkok time)")
print(f"Radius   : {SEARCH_RADIUS_M/1000:.0f} km (fixed) — nearest station selected")
print(f"Chunks   : {len(CHUNKS)} × 3-day windows\n")

summary_rows     = []
no_data_stations = []

for station in STATIONS:
    sname = station["name"]
    slat  = station["lat"]
    slon  = station["lon"]

    print(f"\n{'─' * 65}")
    print(f"Station: {sname}  ({slat}, {slon})")

    chosen, reason = find_nearest_location(slat, slon, station.get("location_id"))

    if chosen is None:
        print(f"  ⛔ {reason}")
        no_data_stations.append({"station": sname, "reason": reason})
        continue

    pm25_sensors = [s for s in chosen["sensors"] if s["param_name"] == "pm25"]
    print(f"  ✔ Nearest match : '{chosen['location_name']}'  ({chosen['dist_m']:.1f} m)")
    print(f"  Provider        : {chosen['provider']} (reference monitor: {chosen['is_monitor']})")
    print(f"  PM2.5 sensors   : {', '.join(str(s['sensor_id']) for s in pm25_sensors)}")

    station_dir = os.path.join(OUT_DIR, sname)
    os.makedirs(station_dir, exist_ok=True)
    station_all_rows = []

    for sensor in pm25_sensors:
        sid   = sensor["sensor_id"]
        units = sensor["param_units"]

        print(f"\n  → Fetching 'pm25' (sensor {sid})...")
        if not probe_sensor_data(sid):
            continue

        hourly = fetch_all_period(sid)
        if not hourly:
            print(f"     ⚠ No data after aggregation.")
            continue

        coverage_report(hourly)

        flat_rows = [
            {
                "station":         sname,
                "openaq_location": chosen["location_name"],
                "location_id":     chosen["location_id"],
                "provider":        chosen["provider"],
                "sensor_id":       sid,
                "parameter":       "pm25",
                "units":           units,
                "dist_m":          round(chosen["dist_m"], 1),
                "radius_used_m":   SEARCH_RADIUS_M,
                "value":           r["value"],
                "n_raw":           r["n_raw"],
                "datetime_utc":    r["datetime_utc"],
                "datetime_local":  r["datetime_local"],
                "openaq_lat":      chosen["lat"],
                "openaq_lon":      chosen["lon"],
            }
            for r in hourly
        ]
        station_all_rows.extend(flat_rows)

        sensor_csv = os.path.join(station_dir, f"pm25_sensor{sid}_{PERIOD_TAG}.csv")
        with open(sensor_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=flat_rows[0].keys())
            writer.writeheader()
            writer.writerows(flat_rows)
        print(f"     ✅ Saved: {sensor_csv}")

    if station_all_rows:
        combined_csv = os.path.join(station_dir, f"pm25_{PERIOD_TAG}.csv")
        with open(combined_csv, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=station_all_rows[0].keys())
            writer.writeheader()
            writer.writerows(station_all_rows)
        print(f"\n  ✅ Combined → {combined_csv}")

    summary_rows.append({
        "station":         sname,
        "station_lat":     slat,
        "station_lon":     slon,
        "openaq_location": chosen["location_name"],
        "location_id":     chosen["location_id"],
        "provider":        chosen["provider"],
        "is_monitor":      chosen["is_monitor"],
        "dist_m":          round(chosen["dist_m"], 1),
        "openaq_lat":      chosen["lat"],
        "openaq_lon":      chosen["lon"],
        "pm25_sensors":    ", ".join(str(s["sensor_id"]) for s in pm25_sensors),
        "radius_used_m":   SEARCH_RADIUS_M,
        "total_rows":      len(station_all_rows),
    })
    time.sleep(0.5)

# ── Summary ────────────────────────────────────────────────────────────────────
if summary_rows:
    os.makedirs(OUT_DIR, exist_ok=True)
    summary_path = os.path.join(OUT_DIR, f"station_sensor_summary_{PERIOD_TAG}.csv")
    # keep the rows of stations fetched in earlier runs; replace only the ones fetched now
    fetched_now = {r["station"] for r in summary_rows}
    earlier = []
    if os.path.exists(summary_path):
        with open(summary_path, newline="", encoding="utf-8-sig") as f:
            earlier = [r for r in csv.DictReader(f) if r["station"] not in fetched_now]
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(earlier + summary_rows)

print(f"\n{'=' * 65}")
print("ALL DONE!")

if summary_rows:
    print("\nStations with data:")
    for row in summary_rows:
        status = "✅" if row["total_rows"] > 0 else "⚠ no data"
        print(f"  {row['station']}: {row['total_rows']} rows  {status}  "
              f"(nearest: '{row['openaq_location']}' @ {row['dist_m']} m)")

if no_data_stations:
    print(f"\n⛔ Stations with NO {PERIOD_LABEL} PM2.5 data ({len(no_data_stations)}):")
    for s in no_data_stations:
        print(f"  {s['station']}: {s['reason']}")
