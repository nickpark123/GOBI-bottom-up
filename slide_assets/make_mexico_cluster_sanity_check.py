"""
REAL data (not synthetic) - a sanity check that Mexico's two rain clusters
(from figures/climate_kmeans_percountry/North_America/anomaly_clusters.csv,
elbow-method k=2) actually look different, not just numerically different.
Two separate images, one per cluster, each with its top-4 best-fitting
members' standardized rain anomaly overlaid - for the viewer to compare
side by side themselves.

Cluster 0 (north/northwest, arid) top 4 by corr_with_centroid:
    Sinaloa, Nayarit, Sonora, Baja California Sur
Cluster 1 (south/central, tropical/highland) top 4 by corr_with_centroid:
    Hidalgo, Puebla, Queretaro, Oaxaca

Plots each province's standardized rain anomaly (the exact feature masked
k-means clustered on: deseasonalized, then z-scored) over the shared window
used for Mexico (2017-03 to 2020-11). Same style as the other slide_assets
figures: plain matplotlib, minimal labeling.

Writes:
  06_mexico_north_cluster_rain.png
  07_mexico_south_cluster_rain.png
"""
import sys
sys.path.insert(0, "scripts")

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from climate_kmeans_anomaly_clustering import build_anomaly_features
from masked_kmeans import nan_zscore

raw = get_segment_filtered_raw(load_region_data("North America"))
os_, oe_ = pd.Timestamp("2017-03-01"), pd.Timestamp("2020-11-01")
records = build_anomaly_features(raw, os_, oe_, max_episode_months=3)
by_prov = {r["province"]: r for r in records if r["country"] == "MEXICO"}

NORTH = ["SINALOA", "NAYARIT", "SONORA", "BAJA CALIFORNIA SUR"]   # cluster 0, top 4 by fit
SOUTH = ["HIDALGO", "PUEBLA", "QUERETARO", "OAXACA"]              # cluster 1, top 4 by fit

COLORS = ["#3d6fb4", "#7fa8d9", "#4a9e5c", "#8c8c3f"]

dates = pd.to_datetime(by_prov[NORTH[0]]["dates"])


def plot_group(provinces, title, out_path):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for prov, color in zip(provinces, COLORS):
        z = nan_zscore(by_prov[prov]["rain_anom"])
        ax.plot(dates, z, color=color, linewidth=2, marker="o", markersize=3,
                label=prov.title())
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("z-score")
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"wrote {out_path}")


plot_group(NORTH, "Mexico north cluster - standardized rain anomaly",
            "slide_assets/06_mexico_north_cluster_rain.png")
plot_group(SOUTH, "Mexico south cluster - standardized rain anomaly",
            "slide_assets/07_mexico_south_cluster_rain.png")
