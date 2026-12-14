"""Map of the 50 matched zones: BMA stations (blue circles) and OpenAQ stations (orange triangles) on a Bangkok basemap.
Coordinates: scenario-2/sc2_fixed_test/zone_locations_bma_openaq.csv (test-period station locations, same as training).

    python3 plot_station_map.py   -> plots_paper/station_map_bma_openaq.{png,pdf}
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW = "--new_coords" in sys.argv   # updated station coordinates (zones not listed keep the data's coordinates)
MARK = "--mark_problems" in sys.argv   # ring the 3 OpenAQ problem areas in sky blue (separate output file)
OUT = Path("plots_paper/station_map_bma_openaq" + ("_new_coords" if NEW else "") + ("_problems" if MARK else ""))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"]})
Z = pd.read_csv("scenario-2/sc2_fixed_test/zone_locations_bma_openaq.csv")
NEW_COORDS = {  # zone: (BMA lat, lon, OpenAQ lat, lon); Bang Khun Thian, Bang Bon, Bang Khen, Khlong Toei and the
    # "as it is" zones keep the data's coordinates
    "bangkholaem": (13.697764, 100.497216, 13.686345, 100.518032),
    "bangrak": (13.7263231, 100.5280479, 13.726136, 100.528055), "bangkapi": (13.765656, 100.647657, 13.766478, 100.647785),
    "bangkhae": (13.696173, 100.409208, 13.704488, 100.421080), "bangkoknoi": (13.7596, 100.4813, 13.760567, 100.478730),
    "bangna": (13.668234, 100.635329, 13.672660, 100.607806), "bangsue": (13.809541, 100.537230, 13.799883, 100.530017),
    "buengkum": (13.785277, 100.669649, 13.785658, 100.673562), "donmueang": (13.910937, 100.595071, 13.894916, 100.586872),
    "dusit": (13.782245, 100.507533, 13.776664, 100.520982), "khannayao": (13.813844, 100.686594, 13.814310, 100.694105),
    "laksi": (13.887508, 100.578935, 13.886080, 100.580822),
    "latphrao": (13.803618, 100.607412, 13.796949, 100.607017), "minburi": (13.813861, 100.732170, 13.812679, 100.724072),
    "phayathai": (13.782009, 100.533889, 13.779048, 100.537840), "phranakhon": (13.763481, 100.498259, 13.756687, 100.494525),
    "ratburana": (13.681940, 100.505802, 13.679001, 100.495922), "ratchathewi": (13.759131, 100.534210, 13.762408, 100.526144),
    "saimai": (13.895154, 100.660503, 13.899419, 100.662665), "saphansung": (13.768911, 100.685704, 13.768625, 100.691820),
    "sathorn": (13.707973, 100.526319, 13.708181, 100.531006), "suanluang": (13.730760, 100.651968, 13.725868, 100.657294)}
if NEW:
    key = Z.zone.str.lower().str.replace(r"[^a-z]", "", regex=True)
    for z, v in NEW_COORDS.items():
        assert (key == z).sum() == 1, z
        Z.loc[key == z, ["bma_test_lat", "bma_test_lon", "openaq_test_lat", "openaq_test_lon"]] = v


def pts(lat, lon):
    return gpd.GeoSeries(gpd.points_from_xy(Z[lon], Z[lat]), crs="EPSG:4326").to_crs(epsg=3857)


bma, oaq = pts("bma_test_lat", "bma_test_lon"), pts("openaq_test_lat", "openaq_test_lon")
# Pathumwan OpenAQ = Samyan Mitrtown (Air4Thai, 13.733136, 100.528290), API-verified 100% identical in the test period
fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(bma.x, bma.y, s=55, marker="o", c="#2a78d6", ec="white", lw=0.8, zorder=3, label=f"BMA station ({len(bma)})")
ax.scatter(oaq.x, oaq.y, s=55, marker="^", c="#eb6834", ec="white", lw=0.8, zorder=4, alpha=0.9,
           label=f"OpenAQ station ({len(oaq)})")
xs, ys = pd.concat([bma.x, oaq.x]), pd.concat([bma.y, oaq.y])
px, py = (xs.max() - xs.min()) * 0.06, (ys.max() - ys.min()) * 0.06
ax.set_xlim(xs.min() - px, xs.max() + px); ax.set_ylim(ys.min() - py, ys.max() + py)
if MARK:   # sky-blue rings around the OpenAQ problem areas (stations of the listed zones, both sources)
    key = Z.zone.str.lower().str.replace(r"[^a-z]", "", regex=True).values
    allb, allo = pts("bma_test_lat", "bma_test_lon"), pts("openaq_test_lat", "openaq_test_lon")
    PROBLEMS = [(("bangbon",), "Bang Bon: BMA and OpenAQ\n4.7 km apart", (12, 0))]   # Bang Khen / Khlong Toei now kept as is
    for zones, text, (dx, dy) in PROBLEMS:
        m = np.isin(key, zones)
        X, Y = np.r_[allb.x[m], allo.x[m]], np.r_[allb.y[m], allo.y[m]]
        c = (X.mean(), Y.mean()); r = max(np.hypot(X - c[0], Y - c[1]).max() * 1.25, 900)
        ax.add_patch(plt.Circle(c, r, fill=False, ec="#29b6f6", lw=2.2, zorder=5))
        ax.annotate(text, (c[0] + r, c[1]), xytext=(dx, dy), textcoords="offset points", fontsize=8, va="center",
                    color="#0b6fa4", fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#29b6f6", lw=0.8, alpha=0.95))
cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution_size=6)   # CARTO needs a key, OSM blocks
ax.set_axis_off()
ax.legend(loc="upper left", fontsize=10, frameon=True, framealpha=0.95)
ax.set_title("BMA and OpenAQ monitoring stations, 50 Bangkok districts", fontweight="bold", fontsize=12)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf")
