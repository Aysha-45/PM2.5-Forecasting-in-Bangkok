"""Set the station coordinates in the scenario-1 COPIES of the data (scenario-1/openaq /, scenario-1/bma/) to the
coordinates used in the station map (plot_station_map.py --new_coords). Only the lat / lon cells are changed (openpyxl,
in place); every other cell is left as it is. The originals in scenario-2/data/ are not touched (they are the backup,
and they are what every pipeline reads). After writing, each file is checked against its scenario-2 original:
same rows, same values in every other column, and the new lat / lon in every row.

    python3 -u scenario-1/set_station_coords.py 2>&1 | tee scenario-1/set_station_coords.log      (from ash_EXP-new/)
"""
from pathlib import Path
import numpy as np, pandas as pd, openpyxl

ROOT = Path(__file__).resolve().parent.parent
EDITS = {  # (folder in scenario-1, file stem): (new lat, new lon)
    ("openaq ", "FIXED_bangkhae"): (13.704488, 100.421080), ("openaq ", "FIXED_bang_kho_laem"): (13.686345, 100.518032),
    ("openaq ", "FIXED_bangkok_noi"): (13.760567, 100.478730), ("openaq ", "FIXED_bangna"): (13.672660, 100.607806),
    ("openaq ", "FIXED_bang_rak"): (13.726136, 100.528055), ("openaq ", "FIXED_bang_sue"): (13.799883, 100.530017),
    ("openaq ", "FIXED_bueng_kum"): (13.785658, 100.673562), ("openaq ", "FIXED_don_mueang"): (13.894916, 100.586872),
    ("openaq ", "FIXED_khan_na_yao"): (13.814310, 100.694105), ("openaq ", "FIXED_laksi"): (13.886080, 100.580822),
    ("openaq ", "FIXED_lat_phrao"): (13.796949, 100.607017), ("openaq ", "FIXED_minburi"): (13.812679, 100.724072),
    ("openaq ", "FIXED_phaya_thai"): (13.779048, 100.537840), ("openaq ", "FIXED_phra_nakhon"): (13.756687, 100.494525),
    ("openaq ", "FIXED_rat_burana"): (13.679001, 100.495922), ("openaq ", "FIXED_ratchathewi"): (13.762408, 100.526144),
    ("openaq ", "FIXED_Sai_Mai"): (13.899419, 100.662665), ("openaq ", "FIXED_Saphan_Sung"): (13.768625, 100.691820),
    ("openaq ", "FIXED_Sathorn"): (13.708181, 100.531006), ("openaq ", "FIXED_Suan_Luang"): (13.725868, 100.657294),
    ("bma", "Bang_Rak_CLEANED"): (13.726323, 100.528048), ("bma", "Dusit_CLEANED"): (13.782245, 100.507533),
    ("bma", "Khan Na Yao_CLEANED"): (13.813844, 100.686594), ("bma", "Minburi_CLEANED"): (13.813861, 100.732170),
    ("bma", "Phaya Thai_CLEANED"): (13.782009, 100.533889), ("bma", "Phra Nakhon_CLEANED"): (13.763481, 100.498259),
}
LAT, LON = {"lat", "latitude"}, {"lon", "lng", "long", "longitude"}

import subprocess, time


def read(p, tries=30):   # iCloud may have offloaded the file: ask for it and wait (Errno 89 = still downloading)
    for i in range(tries):
        try:
            return pd.read_excel(p)
        except OSError:
            subprocess.run(["brctl", "download", str(p)], capture_output=True)
            time.sleep(10)
    raise OSError(f"could not read {p} (iCloud)")


bad = 0
for (folder, stem), (la, lo) in EDITS.items():
    p = ROOT / "scenario-1" / folder / f"{stem}.xlsx"
    orig = ROOT / "scenario-2" / "data" / folder / f"{stem}.xlsx"
    b = read(orig)
    a0 = read(p)
    lac = [c for c in a0.columns if str(c).strip().lower() in LAT]
    loc = [c for c in a0.columns if str(c).strip().lower() in LON]
    assert len(lac) == 1 and len(loc) == 1, (p, list(a0.columns))
    if np.allclose(a0[lac[0]], la, atol=1e-6) and np.allclose(a0[loc[0]], lo, atol=1e-6):
        status = "already set"
    else:
        wb = openpyxl.load_workbook(p)
        ws = wb.worksheets[0]
        head = [str(c.value).strip().lower() if c.value is not None else "" for c in ws[1]]
        ci, cj = head.index(str(lac[0]).strip().lower()) + 1, head.index(str(loc[0]).strip().lower()) + 1
        n = 0
        for r in range(2, ws.max_row + 1):
            if ws.cell(r, 1).value is None and ws.cell(r, ci).value is None:
                continue
            ws.cell(r, ci).value, ws.cell(r, cj).value = la, lo
            n += 1
        wb.save(p)
        status = f"set {n} rows"
    # verify against the scenario-2 original
    a = read(p)
    other = [c for c in b.columns if c not in (lac[0], loc[0])]
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    num = [c for c in other if pd.api.types.is_numeric_dtype(b[c])]
    txt = [c for c in other if c not in num]
    same_other = same_shape and all(np.allclose(a[c], b[c], rtol=0, atol=1e-9, equal_nan=True) for c in num) \
        and all(a[c].astype(str).equals(b[c].astype(str)) for c in txt)
    coords_ok = np.allclose(a[lac[0]], la, atol=1e-6) and np.allclose(a[loc[0]], lo, atol=1e-6)
    old = (round(float(b[lac[0]].iloc[0]), 6), round(float(b[loc[0]].iloc[0]), 6))
    ok = same_other and coords_ok
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {folder.strip():6s} {stem:22s} {status:13s} rows {len(a):5d}  {old} -> ({la}, {lo})"
          f"  other columns unchanged: {same_other}")
print(f"\n{len(EDITS) - bad}/{len(EDITS)} files OK" + ("" if not bad else "  -- CHECK THE BAD ONES"))
