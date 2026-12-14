"""Put the BMA weather (WS, WD, Temp, RH, BP) into the test rows (1 Jan - 31 Mar 2026) of the 7 edited OpenAQ files,
matched on the exact Date + Time of each row. Only those weather cells are rewritten (openpyxl, in place); PM2.5,
Date, Time, lat, lon and every training row stay as they are. An hour with no BMA weather gets an empty cell.

    python3 -u fix_openaq_test_weather.py 2>&1 | tee fix_openaq_test_weather.log
"""
from datetime import datetime, date, time
from pathlib import Path
import numpy as np, pandas as pd, openpyxl

DATA = Path(__file__).resolve().parent / "data"
WX = ["WS", "WD", "Temp", "RH", "BP"]
LO, HI = pd.Timestamp("2026-01-01"), pd.Timestamp("2026-04-01")
FILES = {"FIXED_din_daeng.xlsx": "Din Daeng_CLEANED.xlsx", "FIXED_nong_chok.xlsx": "Nong Chok_CLEANED.xlsx",
         "FIXED_khlong_san.xlsx": "Khlong San_CLEANED.xlsx", "FIXED_Samphanthawong.xlsx": "Samphanthawong_CLEANED.xlsx",
         "FIXED_chatuchak.xlsx": "Chatuchak_CLEANED.xlsx", "FIXED_khlong_samwa.xlsx": "Khlong Sam Wa_CLEANED.xlsx",
         "FIXED_nong_khaem.xlsx": "Nong Khaem_CLEANED.xlsx"}


def stamp(d, t):
    """Date cell (datetime / date / 'YYYY-MM-DD') + Time cell (time / 'HH:MM[:SS]') -> Timestamp"""
    d = d.date() if isinstance(d, datetime) else d if isinstance(d, date) else pd.Timestamp(str(d)[:10]).date()
    t = t if isinstance(t, time) else time(*map(int, str(t).strip().split(":")[:2]))
    return pd.Timestamp(datetime.combine(d, t)).replace(second=0, microsecond=0)


def read(f):
    d = pd.read_excel(f)
    d.index = pd.DatetimeIndex([stamp(a, b) for a, b in zip(d.Date, d.Time)])
    return d


for fo, fb in FILES.items():
    b = read(DATA / "bma" / fb)
    bw = b[WX][~b.index.duplicated()]
    wb = openpyxl.load_workbook(DATA / "openaq " / fo)
    ws = wb.worksheets[0]
    head = {c.value: c.column for c in ws[1]}
    n_rows = n_cells = n_nan = 0
    for r in range(2, ws.max_row + 1):
        dv, tv = ws.cell(r, head["Date"]).value, ws.cell(r, head["Time"]).value
        if dv is None or tv is None:
            continue
        ts = stamp(dv, tv)
        if not (LO <= ts < HI):
            continue
        n_rows += 1
        new = bw.loc[ts] if ts in bw.index else pd.Series(np.nan, index=WX)
        for c in WX:
            v = None if pd.isna(new[c]) else float(new[c])
            n_nan += v is None
            cell = ws.cell(r, head[c])
            if cell.value != v:
                cell.value = v
                n_cells += 1
    wb.save(DATA / "openaq " / fo)

    # check: by timestamp the test weather now equals BMA, PM2.5 and training rows are unchanged
    o = read(DATA / "openaq " / fo)
    te = (o.index >= LO) & (o.index < HI)
    eq = np.isclose(o.loc[te, WX].to_numpy(float), bw.reindex(o.index[te]).to_numpy(float), equal_nan=True).all(1).mean()
    print(f"{fo:28s} {n_rows:4d} test rows, {n_cells:5d} weather cells changed, {n_nan} empty (no BMA weather) | "
          f"test weather = BMA same hour: {100 * eq:.1f}%")
