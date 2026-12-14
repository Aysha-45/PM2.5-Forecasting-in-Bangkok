"""Station map with every zone numbered 1-50 and a numbered zone key beside the map (grouped by district group).
Coordinates: scenario-1/plots_paper/station_coords_sc1_files.csv (written by plot_station_map_sc1_files.py, i.e. the
lat / lon inside the SC1 data files). Groups: scenario-3/sc3_groups.csv.

    python3 -u scenario-1/plot_station_map_numbered.py 2>&1 | tee scenario-1/plots_paper/station_map_numbered.log
-> scenario-1/plots_paper/station_map_bma_openaq_numbered.{png,pdf}, station_map_zone_numbers.csv
"""
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, contextily as cx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe

HERE = Path(__file__).resolve().parent
OUT = HERE / "plots_paper" / "station_map_bma_openaq_numbered"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"]})
NAMES = {"bangbon": "Bang Bon", "bangkapi": "Bang Kapi", "bangkhae": "Bang Khae", "bangkhen": "Bang Khen",
         "bangkholaem": "Bang Kho Laem", "bangkhunthian": "Bang Khun Thian", "bangkoknoi": "Bangkok Noi",
         "bangkokyai": "Bangkok Yai", "bangna": "Bang Na", "bangphlat": "Bang Phlat", "bangrak": "Bang Rak",
         "bangsue": "Bang Sue", "buengkum": "Bueng Kum", "chatuchak": "Chatuchak", "chomthong": "Chom Thong",
         "dindaeng": "Din Daeng", "donmueang": "Don Mueang", "dusit": "Dusit", "huaikhwang": "Huai Khwang",
         "khannayao": "Khan Na Yao", "khlongsamwa": "Khlong Sam Wa", "khlongsan": "Khlong San",
         "khlongtoei": "Khlong Toei", "laksi": "Lak Si", "latkrabang": "Lat Krabang", "latphrao": "Lat Phrao",
         "minburi": "Min Buri", "nongchok": "Nong Chok", "nongkhaem": "Nong Khaem", "pathumwan": "Pathum Wan",
         "phasicharoen": "Phasi Charoen", "phayathai": "Phaya Thai", "phrakhanong": "Phra Khanong",
         "phranakhon": "Phra Nakhon", "pomprapsattruphai": "Pom Prap Sattru Phai", "prawet": "Prawet",
         "ratburana": "Rat Burana", "ratchathewi": "Ratchathewi", "saimai": "Sai Mai",
         "samphanthawong": "Samphanthawong", "saphansung": "Saphan Sung", "sathorn": "Sathon",
         "suanluang": "Suan Luang", "talingchan": "Taling Chan", "thawiwatthana": "Thawi Watthana",
         "thonburi": "Thon Buri", "thungkhru": "Thung Khru", "wangthonglang": "Wang Thonglang",
         "watthana": "Watthana", "yannawa": "Yan Nawa"}
GROUPS = ["Central Bangkok", "Southern Bangkok", "Northern Bangkok", "Eastern Bangkok", "Northern Thonburi",
          "Southern Thonburi"]

C = pd.read_csv(HERE / "plots_paper" / "station_coords_sc1_files.csv")
G = pd.read_csv(HERE.parent / "scenario-3" / "sc3_groups.csv")
C = C.merge(G, on="zone", how="left")
assert C.group.notna().all() and len(C) == 50
C["name"] = C.zone.map(NAMES)
C["g"] = C.group.map({g: i for i, g in enumerate(GROUPS)})
C = C.sort_values(["g", "name"]).reset_index(drop=True)
C["no"] = np.arange(1, len(C) + 1)
C[["no", "zone", "name", "group", "bma_lat", "bma_lon", "openaq_lat", "openaq_lon"]].to_csv(
    HERE / "plots_paper" / "station_map_zone_numbers.csv", index=False)


def pts(lat, lon):
    return gpd.GeoSeries(gpd.points_from_xy(C[lon], C[lat]), crs="EPSG:4326").to_crs(epsg=3857)


bma, oaq = pts("bma_lat", "bma_lon"), pts("openaq_lat", "openaq_lon")
fig = plt.figure(figsize=(12, 8.6))
ax = fig.add_axes([0.0, 0.0, 0.76, 0.94])
for i in range(len(C)):   # thin line from each BMA station to its zone's OpenAQ station, so far-apart pairs are clear
    ax.plot([bma.x[i], oaq.x[i]], [bma.y[i], oaq.y[i]], color="#7a7a7a", lw=0.7, alpha=0.8, zorder=2)
ax.scatter(bma.x, bma.y, s=40, marker="o", c="#2a78d6", ec="white", lw=0.7, zorder=3, label=f"BMA station ({len(bma)})")
ax.scatter(oaq.x, oaq.y, s=40, marker="^", c="#eb6834", ec="white", lw=0.7, zorder=4, alpha=0.9,
           label=f"OpenAQ station ({len(oaq)})")
xs, ys = pd.concat([bma.x, oaq.x]), pd.concat([bma.y, oaq.y])
px, py = (xs.max() - xs.min()) * 0.05, (ys.max() - ys.min()) * 0.05
ax.set_xlim(xs.min() - px, xs.max() + px); ax.set_ylim(ys.min() - py, ys.max() + py)
halo = [pe.withStroke(linewidth=2.2, foreground="white")]
for i, r in C.iterrows():   # number next to the BMA station, nudged away from its OpenAQ partner
    bx, by, ox, oy = bma.x[i], bma.y[i], oaq.x[i], oaq.y[i]
    d = np.array([bx - ox, by - oy]); n = np.hypot(*d)
    d = d / n if n > 50 else np.array([0.7, 0.7])
    ax.annotate(str(r.no), (bx, by), xytext=(7 * d[0], 7 * d[1]), textcoords="offset points", fontsize=7.5,
                fontweight="bold", color="#1f1f1f", ha="center", va="center", zorder=6, path_effects=halo)
cx.add_basemap(ax, source=cx.providers.Esri.WorldGrayCanvas, zoom=11, attribution_size=6)
ax.set_axis_off()
ax.legend(loc="upper left", fontsize=9.5, frameon=True, framealpha=0.95)

# zone key: two columns, grouped by district group
k = fig.add_axes([0.765, 0.0, 0.235, 0.94]); k.set_axis_off()
lines = []
for g in GROUPS:
    lines.append((g, True))
    lines += [(f"{r.no:>2d}  {r['name']}", False) for _, r in C[C.group == g].iterrows()]
half = int(np.ceil(len(lines) / 2))
while lines[half - 1][1]:   # never end a column on a group header
    half += 1
for col, chunk in enumerate((lines[:half], lines[half:])):
    y = 0.98
    for text, head in chunk:
        if head and y < 0.98:
            y -= 0.010
        k.text(0.0 + 0.53 * col, y, text, fontsize=7.4 if head else 7.0, fontweight="bold" if head else "normal",
               va="top", transform=k.transAxes, color="#1f1f1f" if head else "#333333")
        y -= 0.0245
fig.suptitle("BMA and OpenAQ monitoring stations, 50 Bangkok districts", fontweight="bold", fontsize=12.5, y=0.985)
for ext in ("png", "pdf"):
    fig.savefig(f"{OUT}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
print("saved ->", OUT, ".png/.pdf")
