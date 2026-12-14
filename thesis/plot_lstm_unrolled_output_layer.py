"""Figure: the LSTM cell unrolled over the 24 input hours (same gate weights every hour), then the
output layer (W_y, b_y) used once on h_24 to give the forecast. Drawing only, no data, no training.

    cd <project> && python3 -u thesis/plot_lstm_unrolled_output_layer.py 2>&1 | tee thesis/plot_lstm_unrolled_output_layer.log
-> thesis/lstm_unrolled_output_layer.png
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FS = 22
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
fig, ax = plt.subplots(figsize=(22, 6.2), facecolor="white")
ax.set_xlim(0, 22); ax.set_ylim(-0.6, 6.5); ax.axis("off")

CELL, CELL_EDGE = "#E8F3D6", "#2E7D32"
OUT, OUT_EDGE = "#FCE4D6", "#C55A11"


def box(x, y, w, h, fc, ec, text, fs=FS, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.25", fc=fc, ec=ec, lw=2.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, col="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=col, mutation_scale=25))


xs = [0.6, 3.4, 8.2]                       # three cells shown + dots
labels = ["$t-23$", "$t-22$", "$t$"]
for x, lab in zip(xs, labels):
    box(x, 2.4, 2.0, 1.5, CELL, CELL_EDGE, "LSTM\ncell")
    arrow(x + 1.0, 0.95, x + 1.0, 2.35)
    ax.text(x + 1.0, 0.55, f"$x_{{{lab[1:-1]}}}$", ha="center", va="center", fontsize=FS + 2)
arrow(2.65, 3.15, 3.35, 3.15)
ax.text(2.95, 3.45, "$h$", ha="center", fontsize=FS - 2)
arrow(5.45, 3.15, 6.0, 3.15)
ax.text(6.9, 3.15, "· · ·", ha="center", va="center", fontsize=FS + 8, fontweight="bold")
arrow(7.6, 3.15, 8.15, 3.15)

# bracket over the cells: same gate weights every hour
ax.plot([0.6, 0.6, 10.2, 10.2], [4.25, 4.45, 4.45, 4.25], color=CELL_EDGE, lw=2.5)
ax.text(5.4, 4.95, "Gate weights $W_f, W_i, W_c, W_o$ and biases $b_f, b_i, b_c, b_o$",
        ha="center", va="center", fontsize=FS, color=CELL_EDGE, fontweight="bold")
ax.text(5.4, 5.45, "Inside the LSTM: build the memory, hour by hour", ha="center", va="center", fontsize=FS,
        color=CELL_EDGE, style="italic")
ax.text(5.4, -0.35, "24 hourly input vectors", ha="center", va="center", fontsize=FS - 2, color="#555555")

ax.text(11.0, 6.05, "All weights and biases (green and orange) are learned in training and together form $\\theta_k$",
        ha="center", va="center", fontsize=FS, color="#1F3864", fontweight="bold")
# h_24 -> output layer -> forecast
arrow(10.25, 3.15, 12.6, 3.15)
ax.text(11.4, 3.5, "$h_{24}$", ha="center", fontsize=FS + 2)
ax.text(11.4, 2.55, "final memory\n(a vector)", ha="center", va="center", fontsize=FS - 4, color="#555555")
box(12.7, 2.2, 3.6, 1.9, OUT, OUT_EDGE, "Output layer\n$W_y,\\ b_y$")
ax.text(14.5, 4.95, "Converts the final memory into the forecast", ha="center", va="center", fontsize=FS, color=OUT_EDGE,
        fontweight="bold")
ax.text(14.5, 1.55, "$\\hat{y} = W_y^{\\top} h_{24} + b_y$", ha="center", va="center", fontsize=FS, color=OUT_EDGE)
arrow(16.4, 3.15, 18.0, 3.15)
box(18.1, 2.4, 3.4, 1.5, "white", "#1F3864", "$\\hat{y}_{k,t+H}$\nPM$_{2.5}$ forecast\n(one number)", fs=FS - 1)

OUT_PNG = Path("thesis/lstm_unrolled_output_layer.png")
fig.savefig(OUT_PNG, dpi=200, facecolor="white", bbox_inches="tight")   # PNG only
print("saved ->", OUT_PNG)
