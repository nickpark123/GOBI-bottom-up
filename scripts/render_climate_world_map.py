"""
Join every region's per-country anomaly-cluster map (from
climate_kmeans_percountry_anomaly.py's elbow-method results, the "all_maps"
set) into one combined world map - same idea as render_world_map.py did for
the GOBI regulation-type results, but for climate clusters instead.

Colors are assigned globally across every clustered country in the whole
dataset (see assign_combined_colors in render_climate_percountry_map.py), not
per-region, so two countries from DIFFERENT regions never coincidentally
share a color either - the same problem that was fixed for a single region's
combined map, now fixed at the world scale too. Every country in every region
gets a context outline (grey has-gaps / white not-enough-data / colored
clustered), even ones with no clustering result at all.

Usage:
    python scripts/render_climate_world_map.py

Reads figures/climate_kmeans_percountry/<Region>/{anomaly_clusters,province_status}.csv
    for all 9 regions (elbow-method results only, not _gapstat/_rawstd)
Writes figures/climate_kmeans_percountry/world_map.png
"""
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from build_map_data import load_adm1_names, add_boundaries
from climate_kmeans_clustering import load_region_data
from render_climate_percountry_map import (
    load_province_table, assign_combined_colors, build_gdf_clusters,
)
import render_regulation_maps as rrm

REGIONS = ["Caribbean", "Central America", "East Asia", "Middle East",
           "North America", "Pacific", "South America", "South Asia", "Southeast Asia"]

WORLD_BOUNDS = (-169, 191, -58, 84)  # same window render_world_map.py uses


def main():
    prov_frames = []
    all_countries = set()

    for region in REGIONS:
        out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
        prov = load_province_table(out_dir)
        prov_frames.append(prov)
        raw = load_region_data(region)
        all_countries |= set(raw["country"].unique())

    prov_all = pd.concat(prov_frames, ignore_index=True)
    adm1 = load_adm1_names()
    prov_all = add_boundaries(prov_all, adm1)

    n_check = (prov_all["match"] == "CHECK").sum()
    if n_check:
        print(f"note: {n_check} province(s) matched with low confidence (CHECK)")

    prov_all = assign_combined_colors(prov_all)  # global uniqueness, not per-region
    gdf = build_gdf_clusters(prov_all, color_col="combined_color")

    context_df = pd.DataFrame({"country": sorted(all_countries)})
    context = rrm.build_context_gdf(context_df)

    # every country on earth, filled plain white, so untested countries show
    # as landmass instead of empty space - same basemap render_world_map.py
    # uses for the GOBI results world map
    world_basemap = gpd.read_file("figures/regulation_maps/boundaries/world_countries.geojson")

    fig = plt.figure(figsize=(30, 15), facecolor="white")
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.9])
    world_basemap.plot(ax=ax, color="#ffffff", edgecolor="#888888", linewidth=0.6)
    rrm.plot_layers(ax, context, gdf, label=True)

    ax.set_xlim(WORLD_BOUNDS[0], WORLD_BOUNDS[1])
    ax.set_ylim(WORLD_BOUNDS[2], WORLD_BOUNDS[3])
    ax.set_aspect(1)
    ax.set_facecolor("#EEF5F8")
    ax.set_axis_off()
    fig.suptitle("Global climate anomaly clusters (per-country, elbow-method k)\n"
                 "colored = clustered, grey = has gaps, white = not enough data / not tested",
                 fontsize=20, y=0.98)

    out_path = "figures/climate_kmeans_percountry/world_map.png"
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"wrote {out_path} ({len(gdf)} polygons, {len(all_countries)} countries in context)")


if __name__ == "__main__":
    main()
