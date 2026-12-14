"""Station map drawn straight from the SC1 data files: the lat / lon inside scenario-1/bma/*.xlsx (blue circles) and
scenario-1/openaq /*.xlsx (orange triangles). No coordinates are typed in here. Zone -> file names come from
scenario-2/sc2_fixed_test/zone_locations_bma_openaq.csv (bma_file, openaq_file columns).
If iCloud has a scenario-1 file in the cloud only, the identical scenario-2/data original is read instead (only when the
two have the same size) and this is printed.

    python3 -u scenario-1/plot_station_map_sc1_files.py 2>&1 | tee scenario-1/plots_paper/station_map_sc1_files.log
-> scenario-1/plots_paper/station_map_bma_openaq_sc1_files.{png,pdf}, station_coords_sc1_files.csv
"""
import os, signal, subprocess
from pathlib import Path
import pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "plots_paper" / "station_map_bma_openaq_sc1_files"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"]})
Z = pd.read_csv(ROOT / "scenario-2" / "sc2_fixed_test" / "zone_locations_bma_openaq.csv")


class T(Exception):
    pass


signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(T()))


def cloud_only(p):
    return "dataless" in subprocess.run(["ls", "-lO", str(p)], capture_output=True, text=True).stdout


def coords(folder, name):
    p = HERE / folder / name
    src = "scenario-1"
    if cloud_only(p):
        o = ROOT / "scenario-2" / "data" / folder / name
        assert os.path.getsize(o) == os.path.getsize(p), f"{p} is cloud-only and differs from {o}"
        p, src = o, "scenario-2 original (scenario-1 copy is iCloud-only, same size)"
    signal.alarm(60)
    try:
        d = pd.read_excel(p)
    finally:
        signal.alarm(0)
    la = [c for c in d.columns if str(c).strip().lower() in {"lat", "latitude"}][0]
    lo = [c for c in d.columns if str(c).strip().lower() in {"lon", "lng", "long", "longitude"}][0]
    u = d[[la, lo]].dropna().round(6).drop_duplicates()
    if len(u) != 1:
        print(f"  note: {folder.strip()}/{name} has {len(u)} locations, using the first")
    return float(u.iloc[0, 0]), float(u.iloc[0, 1]), src


rows = []
for z, bf, of in zip(Z.zone, Z.bma_file, Z.openaq_file):
    bla, blo, bs = coords("bma", bf)
    ola, olo, os_ = coords("openaq ", of)
    rows.append(dict(zone=z, bma_file=bf, bma_lat=bla, bma_lon=blo, openaq_file=of, openaq_lat=ola, openaq_lon=olo))
    for s, f in ((bs, bf), (os_, of)):
        if s != "scenario-1":
            print(f"  {f}: read from {s}")
C = pd.DataFrame(rows)
C.to_csv(HERE / "plots_paper" / "station_coords_sc1_files.csv", index=False)
print(C.to_string(index=False))


def pts(lat, lon):
    return gpd.GeoSeries(gpd.points_from_xy(C[lon], C[lat]), crs="EPSG:4326").to_crs(epsg=3857)


bma, oaq = pts("bma_lat", "bma_lon"), pts("openaq_lat", "openaq_lon")
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(bma.x, bma.y, s=55, marker="o", c="#2a78d6", ec="white", lw=0.8, zorder=3, label=f"BMA station ({len(bma)})")
ax.scatter(oaq.x, oaq.y, s=55, marker="^", c="#eb6834", ec="white", lw=0.8, zorder=4, alpha=0.9,
           label=f"OpenAQ station ({len(oaq)})")
xs, ys = pd.concat([bma.x, oaq.x]), pd.concat([bma.y, oaq.y])
px, py = (xs.max() - xs.min()) * 0.06, (ys.max() - ys.min()) * 0.06
ax.set_xlim(xs.min() - px, xs.max() + px); ax.set_ylim(ys.min() - py, ys.max() + py)
cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution_size=6)
ax.set_axis_off()
ax.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.95)
ax.set_title("BMA and OpenAQ monitoring stations, 50 Bangkok districts", fontweight="bold", fontsize=12)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf")
