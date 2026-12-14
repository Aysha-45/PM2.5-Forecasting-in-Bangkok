"""SC3 new: the heatmap used to rank the partner groups -- mean PM2.5 Pearson correlation within and between the six
district groups, BMA and OpenAQ (training period only). Same style as scenario-3/plot/plot_6groups_pearson.py, but the
values are computed (group_corr_{org}.csv from build_sc3_new.py), not typed in; they are checked against the typed
2-decimal values of that figure (scenario-3/plot/bangkok_6groups_pm25_corr_pearson.csv) when it is available.
No training.

    cd sc3_new && python3 -u plot_group_corr_heatmap.py 2>&1 | tee plots/group_corr_heatmap.log
-> plots/group_corr_heatmap.{png,csv}
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "plots" / "group_corr_heatmap"
OUT.parent.mkdir(exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
ORDER = ["Central Bangkok", "Southern Bangkok", "Northern Bangkok", "Eastern Bangkok", "Northern Thonburi", "Southern Thonburi"]
LAB = ["Central", "Southern", "Northern", "Eastern", "N. Thonburi", "S. Thonburi"]
VMIN, VMAX = 0.60, 0.95
typed = Path(HERE.parent / "scenario-3/plot/bangkok_6groups_pm25_corr_pearson.csv")

fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))
rows = []
for ax, (org, title) in zip(axes, (("bma", "BMA"), ("openaq", "OpenAQ"))):
    m = pd.read_csv(HERE / f"group_corr_{org}.csv", index_col=0).loc[ORDER, ORDER].values
    assert np.allclose(m, m.T), org
    if typed.exists():
        t = pd.read_csv(typed); t = t[t.client == title].pivot(index="group_a", columns="group_b", values="pearson").loc[LAB, LAB]
        print(f"{title}: computed vs heatmap figure (2 decimals): max |diff| {np.abs(np.round(m, 2) - t.values).max():.3f}")
    im = ax.imshow(m, cmap="YlOrRd", vmin=VMIN, vmax=VMAX)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=11,
                    fontweight="bold" if i == j else "normal", color="white" if m[i, j] >= 0.885 else "black")
            rows.append({"client": title, "group_a": LAB[i], "group_b": LAB[j], "pearson": round(m[i, j], 4)})
    ax.set_xticks(range(6)); ax.set_xticklabels(LAB, rotation=35, ha="right", fontsize=10.5)
    ax.set_yticks(range(6)); ax.set_yticklabels(LAB, fontsize=10.5)
    ax.set_title(title, fontweight="bold", fontsize=13)
fig.subplots_adjust(left=0.08, right=0.89, bottom=0.17, top=0.86, wspace=0.28)
cax = fig.add_axes([0.915, 0.22, 0.016, 0.58])
cb = fig.colorbar(im, cax=cax); cb.set_label("mean PM$_{2.5}$ Pearson correlation (diagonal = within group)", fontsize=10)
fig.suptitle("Mean PM$_{2.5}$ Pearson correlation within and between the six zone groups", fontsize=13.5, y=0.965)
pd.DataFrame(rows).to_csv(f"{OUT}.csv", index=False)
fig.savefig(f"{OUT}.png", dpi=300, facecolor="white")          # PNG only
print("saved ->", f"{OUT}.png/.csv")
