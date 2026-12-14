"""SC4 map: zone positions (km), centroid zones (yellow) labelled "Group (zone)", arrows = nearest group
(m = 1) with distance. No training.
Zone position = mean of its BMA and OpenAQ station coordinates (as in build_sc4_new.py);
centroid zones / nearest groups / km from data/sc4_centroid_zones.csv.

    cd <project> && python3 -u sc4_new/plot_sc4_centroid_map_grouplabels.py 2>&1 | tee sc4_new/plots/sc4_centroid_map_grouplabels.log
-> sc4_new/plots/sc4_centroid_map_grouplabels.png
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = Path("sc4_new")
OUT = H / "plots" / "sc4_centroid_map_grouplabels.png"
FS = 18
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
LAT0, LON0 = 13.8, 100.5
KX, KY = 111.32 * np.cos(np.radians(LAT0)), 110.57

G = pd.read_csv(H / "groups.csv").set_index("zone").group
st = [pd.read_csv(Path("sc3_new/data/prepared") / f"{o}_stations.csv").set_index("station")[["lat", "lon"]]
      for o in ("bma", "openaq")]
P = (st[0].loc[G.index] + st[1].loc[G.index]) / 2
P["x"], P["y"] = (P.lon - LON0) * KX, (P.lat - LAT0) * KY
T = pd.read_csv(H / "data/sc4_centroid_zones.csv").set_index("group")

SHORT = {"Central Bangkok": "Central", "Eastern Bangkok": "Eastern", "Northern Bangkok": "Northern",
         "Northern Thonburi": "N. Thonburi", "Southern Bangkok": "Southern", "Southern Thonburi": "S. Thonburi"}
ZNAME = {"ratchathewi": "Ratchathewi", "minburi": "Min Buri", "bangkhen": "Bang Khen", "bangkokyai": "Bangkok Yai",
         "khlongtoei": "Khlong Toei", "bangkhunthian": "Bang Khun Thian"}
COL = {"Central Bangkok": "#1f77b4", "Eastern Bangkok": "#ff7f0e", "Northern Bangkok": "#2ca02c",
       "Northern Thonburi": "#d62728", "Southern Bangkok": "#9467bd", "Southern Thonburi": "#8c564b"}
# label offsets (points) so labels sit clear of arrows
OFF = {"Central Bangkok": (-18, 10, "right"), "Eastern Bangkok": (14, -24, "left"),
       "Northern Bangkok": (-18, 10, "right"), "Northern Thonburi": (-20, -4, "right"),
       "Southern Bangkok": (18, -12, "left"), "Southern Thonburi": (18, -6, "left")}

fig, ax = plt.subplots(figsize=(17, 8.6), facecolor="white")
for g in COL:
    d = P[G.loc[P.index] == g]
    ax.scatter(d.x, d.y, s=70, color=COL[g], alpha=0.85, label=f"{g} ({len(d)})", zorder=2)
for g, r in T.iterrows():
    z = r.centroid_zone
    ax.scatter(P.loc[z, "x"], P.loc[z, "y"], s=420, color="#E8B517", edgecolor="black", lw=1.5, zorder=4,
               label="centroid zone" if g == "Central Bangkok" else None)
    ax.annotate(f"{SHORT[g]} ({ZNAME[z]})", (P.loc[z, "x"], P.loc[z, "y"]), xytext=OFF[g][:2], textcoords="offset points",
                fontsize=FS, fontweight="bold", zorder=6, ha=OFF[g][2], va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.6))
    # arrow to nearest group's centroid zone
    q = r.nearest_group_zone
    x0, y0, x1, y1 = P.loc[z, "x"], P.loc[z, "y"], P.loc[q, "x"], P.loc[q, "y"]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=3,
                arrowprops=dict(arrowstyle="-|>", lw=2, color="black", mutation_scale=22, shrinkA=13, shrinkB=13))
    print(f"{SHORT[g]:12s} centroid {ZNAME[z]:16s} -> nearest {SHORT[r.nearest_group]:12s} {r.nearest_km:5.1f} km")
done = set()
for g, r in T.iterrows():
    key = tuple(sorted((g, r.nearest_group)))
    if key in done:
        continue
    done.add(key)
    z, q = r.centroid_zone, r.nearest_group_zone
    mx, my = (P.loc[z, "x"] + P.loc[q, "x"]) / 2, (P.loc[z, "y"] + P.loc[q, "y"]) / 2
    ax.text(mx, my, f"{r.nearest_km:.1f} km", fontsize=FS - 3, ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
ax.set_xlabel("km east of 100.5° E", fontsize=FS); ax.set_ylabel("km north of 13.8° N", fontsize=FS)
ax.tick_params(labelsize=FS - 2); ax.grid(alpha=0.3); ax.set_aspect("equal")
ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=FS - 3, frameon=False, markerscale=0.8)
fig.tight_layout()
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor="white")   # PNG only
print("saved ->", OUT)
