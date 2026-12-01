"""
Illustrative (synthetic, not real project data) figure for slides: how the
masked distance in masked_kmeans.py is actually computed when a province is
missing a month - skip that month for BOTH the difference and the count
used to average, rather than filling in a guessed value. Same style as the
other slide_assets figures: plain matplotlib, light background, minimal
labeling, no narrative paragraphs - just the worked numbers, so the
presenter narrates it.

Writes: slide_assets/05_masked_distance_worked_example.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

MONTHS = ["m1", "m2", "m3", "m4", "m5", "m6"]
PROVINCE_A = [-0.5, 1.2, 0.3, None, -0.8, 1.1]
CENTROID_1 = [-0.4, 1.0, 0.5, 0.2, -0.6, 0.9]
CENTROID_2 = [1.3, -0.7, -1.0, -0.3, 0.9, -1.2]

WIN_COLOR = "#3d6fb4"   # same blue used for rainfall in 03_standardized_rain_timeseries.png
LOSE_COLOR = "#d9433f"  # same red used for temperature in 04_standardized_temp_timeseries.png
MUTED = "#999999"       # same grey used for the zero-line in the other slide_assets charts
INK = "#111111"

def fmt(v):
    return "—" if v is None else f"{v:+.1f}"

def diff_sq(a, c):
    diffs, sqs = [], []
    for av, cv in zip(a, c):
        if av is None:
            diffs.append(None)
            sqs.append(None)
        else:
            d = av - cv
            diffs.append(d)
            sqs.append(round(d * d, 4))
    return diffs, sqs

d1, sq1 = diff_sq(PROVINCE_A, CENTROID_1)
d2, sq2 = diff_sq(PROVINCE_A, CENTROID_2)
n_valid = sum(1 for v in PROVINCE_A if v is not None)
sum1, sum2 = sum(v for v in sq1 if v is not None), sum(v for v in sq2 if v is not None)
mean1, mean2 = sum1 / n_valid, sum2 / n_valid

fig, ax = plt.subplots(figsize=(10, 7.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

col_x = [2.6 + i * 1.05 for i in range(6)]
label_x = 0.3

def row(y, label, values, bold=False, color=INK, fmt_fn=fmt):
    ax.text(label_x, y, label, fontsize=13, fontweight="bold" if bold else "normal",
            color=color, va="center", ha="left")
    for x, v in zip(col_x, values):
        ax.text(x, y, fmt_fn(v), fontsize=13, color=color, va="center", ha="center")

# header
for x, m in zip(col_x, MONTHS):
    ax.text(x, 9.4, m, fontsize=12, color=MUTED, va="center", ha="center")
ax.plot([0, 9.6], [9.05, 9.05], color="#dddddd", linewidth=1)

row(8.5, "Province A", PROVINCE_A, bold=True)
ax.plot([0, 9.6], [8.05, 8.05], color="#dddddd", linewidth=1)

row(7.5, "Centroid 1", CENTROID_1, bold=True)
row(6.9, "difference", d1, color=MUTED, fmt_fn=lambda v: "skip" if v is None else f"{v:+.1f}")
row(6.3, "squared", sq1, color=MUTED, fmt_fn=lambda v: "—" if v is None else f"{v:.2f}")
ax.text(8.6, 6.3, f"{sum1:.2f} ÷ {n_valid} =", fontsize=12, color=MUTED, va="center", ha="left")

badge1 = FancyBboxPatch((8.55, 5.3), 1.35, 0.62, boxstyle="round,pad=0.05,rounding_size=0.08",
                         facecolor=WIN_COLOR, edgecolor="none", transform=ax.transData)
ax.add_patch(badge1)
ax.text(8.55 + 1.35 / 2, 5.3 + 0.31, f"{mean1:.2f}", fontsize=15, fontweight="bold",
        color="white", va="center", ha="center")

ax.plot([0, 9.6], [4.55, 4.55], color="#dddddd", linewidth=1)

row(3.8, "Centroid 2", CENTROID_2, bold=True)
row(3.2, "difference", d2, color=MUTED, fmt_fn=lambda v: "skip" if v is None else f"{v:+.1f}")
row(2.6, "squared", sq2, color=MUTED, fmt_fn=lambda v: "—" if v is None else f"{v:.2f}")
ax.text(8.6, 2.6, f"{sum2:.2f} ÷ {n_valid} =", fontsize=12, color=MUTED, va="center", ha="left")

badge2 = FancyBboxPatch((8.55, 1.6), 1.35, 0.62, boxstyle="round,pad=0.05,rounding_size=0.08",
                         facecolor=LOSE_COLOR, edgecolor="none", transform=ax.transData)
ax.add_patch(badge2)
ax.text(8.55 + 1.35 / 2, 1.6 + 0.31, f"{mean2:.2f}", fontsize=15, fontweight="bold",
        color="white", va="center", ha="center")

ax.text(0.3, 0.55, "Province A joins Centroid 1 - smaller average wins.",
        fontsize=12, color=INK, va="center", ha="left")
ax.text(0.3, 0.05, "m4 is missing for Province A - skipped for both centroids, not filled in.",
        fontsize=11, color=MUTED, va="center", ha="left")

plt.tight_layout()
out = "slide_assets/05_masked_distance_worked_example.png"
fig.savefig(out, dpi=160)
print(f"wrote {out}")
