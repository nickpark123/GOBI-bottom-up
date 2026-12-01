"""
Illustrative (synthetic, not real project data) figures for slides: one
monsoon-province rainfall series carried through the three pipeline steps -
raw -> deseasonalized -> standardized - so they can be shown as step 1/2/3.
Same style as slide_assets/make_standardized_rds_figure.py: plain matplotlib
defaults, minimal labeling (title + axis labels only), no explanatory
callouts, so the presenter narrates it themselves.

Writes into slide_assets/:
  01_raw_timeseries.png                 - raw monthly rainfall, 2 years
  02_deseasonalized_timeseries.png      - each month minus its own
                                           climatological average
  03_standardized_rain_timeseries.png   - deseasonalized rainfall, divided by
                                           its own std (mean 0, unit variance)
  04_standardized_temp_timeseries.png   - same treatment (deseasonalize then
                                           standardize) applied to a separate
                                           synthetic temperature series - the
                                           companion to 03, meant to sit next
                                           to it (e.g. before concatenating
                                           into one feature vector)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(3)

# ---- synthetic monsoon rainfall, 2 years, 24 months ------------------------
month_clim = np.array([15, 12, 25, 90, 260, 330, 300, 250, 140, 35, 15, 10])  # mm
n_years = 2
noise = rng.normal(0, 12, 24)
rain = np.tile(month_clim, n_years).astype(float) + noise
rain = np.clip(rain, 2, None)
rain[12 + 6] = month_clim[6] - 90  # a real drought: July yr2, 90mm below its own normal

months = np.arange(24)

# ---- 1. raw ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(months, rain, color="#3d6fb4", width=0.72)
ax.set_xticks([5.5, 17.5])
ax.set_xticklabels(["year 1", "year 2"])
ax.set_title("1. Raw rainfall (mm)")
ax.set_ylabel("mm")
plt.tight_layout()
fig.savefig("slide_assets/01_raw_timeseries.png", dpi=160)
plt.close(fig)

# ---- 2. deseasonalized --------------------------------------------------
clim_tiled = np.tile(month_clim, n_years).astype(float)
anomaly = rain - clim_tiled

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(months, anomaly, color="#3d6fb4", width=0.72)
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set_xticks([5.5, 17.5])
ax.set_xticklabels(["year 1", "year 2"])
ax.set_title("2. Deseasonalized (mm anomaly)")
ax.set_ylabel("mm anomaly")
plt.tight_layout()
fig.savefig("slide_assets/02_deseasonalized_timeseries.png", dpi=160)
plt.close(fig)

# ---- 3. standardized rainfall --------------------------------------------
rain_standardized = anomaly / anomaly.std()

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(months, rain_standardized, color="#3d6fb4", width=0.72)
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set_xticks([5.5, 17.5])
ax.set_xticklabels(["year 1", "year 2"])
ax.set_title("Standardized rainfall (z-score)")
ax.set_ylabel("z-score")
plt.tight_layout()
fig.savefig("slide_assets/03_standardized_rain_timeseries.png", dpi=160)
plt.close(fig)

# ---- 4. standardized temperature ------------------------------------------
# same treatment as rainfall (deseasonalize, then standardize), separate
# synthetic series - the companion series to sit alongside rainfall
temp_clim = np.array([24, 24.5, 26, 27.5, 28, 27, 26.5, 26.5, 27, 26.5, 25, 24])  # deg C
temp_noise = rng.normal(0, 0.6, 24)
temp = np.tile(temp_clim, n_years).astype(float) + temp_noise
temp[12 + 3] += 2.5  # a warm spell: April yr2, 2.5C above its own normal

temp_clim_tiled = np.tile(temp_clim, n_years).astype(float)
temp_anomaly = temp - temp_clim_tiled
temp_standardized = temp_anomaly / temp_anomaly.std()

fig, ax = plt.subplots(figsize=(9, 4.5))
ax.bar(months, temp_standardized, color="#d9433f", width=0.72)
ax.axhline(0, color="#999999", linewidth=0.8)
ax.set_xticks([5.5, 17.5])
ax.set_xticklabels(["year 1", "year 2"])
ax.set_title("Standardized temperature (z-score)")
ax.set_ylabel("z-score")
plt.tight_layout()
fig.savefig("slide_assets/04_standardized_temp_timeseries.png", dpi=160)
plt.close(fig)

print("wrote slide_assets/01_raw_timeseries.png")
print("wrote slide_assets/02_deseasonalized_timeseries.png")
print("wrote slide_assets/03_standardized_rain_timeseries.png")
print("wrote slide_assets/04_standardized_temp_timeseries.png")
