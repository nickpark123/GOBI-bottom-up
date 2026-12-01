"""
Render a map of the k-means climate clusters from climate_kmeans_clustering.py,
the same way render_regulation_maps.py renders regulation types - real
province boundaries from geoBoundaries, colored by assigned cluster instead
of regulation type. Reuses the same boundary-matching (build_map_data.py)
and drawing machinery (render_regulation_maps.py) as the regulation maps, so
country outlines/insets/labels behave identically.

Usage:
    python scripts/render_climate_cluster_map.py "South America"

Reads figures/climate_kmeans/<Region>/province_clusters.csv (written by
climate_kmeans_clustering.py).

Writes figures/climate_kmeans/<Region>/cluster_map.png
"""
import argparse
import os

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from build_map_data import ISO3, load_adm1_names, add_boundaries
import render_regulation_maps as rrm

CLUSTER_COLORS = ["#4a7fb5", "#d9433f", "#4a9e5c", "#e8a13a",
                  "#7b52ab", "#3fb8c9", "#c9527b", "#8c8c3f"]


def build_gdf_clusters(prov):
    rows = []
    for country, iso in [(c, ISO3.get(c)) for c in prov["country"].unique()]:
        if iso is None:
            continue
        geoms = rrm.load_country_geoms(iso)
        sub = prov[prov["country"] == country]
        for _, r in sub.iterrows():
            if r["match"] not in rrm.GOOD_MATCH:
                continue
            geom = geoms.get(r["boundary_name"])
            if geom is None:
                continue
            rows.append({
                "country": country, "province": r["province"],
                "color": r["color"], "is_adm0": r["boundary_name"].endswith(" ADM0"),
                "geometry": geom,
            })
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def render(region, prov, k, out_path):
    context = rrm.build_context_gdf(prov)
    gdf = build_gdf_clusters(prov)
    if gdf.empty and context.empty:
        print(f"  no plottable geometry for '{region}'")
        return None

    context = context.copy()
    context["max_dim"] = context["geometry"].apply(
        lambda g: max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]))
    small = sorted(context[context["max_dim"] < rrm.SMALL_MAX_DIM]["country"])

    n_insets = len(small)
    fig = plt.figure(figsize=(10, 8 + (2.2 if n_insets else 0)))
    if n_insets:
        ax = fig.add_axes([0.05, 0.22, 0.9, 0.73])
    else:
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])

    main_context = context[~context["country"].isin(small)]
    main_gdf = gdf[~gdf["country"].isin(small)]
    rrm.plot_layers(ax, main_context, main_gdf)
    ax.set_title(f"{region}: climate clusters (k={k})", fontsize=14)
    ax.set_axis_off()

    handles = [plt.Rectangle((0, 0), 1, 1, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                              label=f"cluster {c}") for c in range(k)]
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)

    for i, country in enumerate(small):
        left = 0.03 + i * (0.94 / n_insets)
        iax = fig.add_axes([left, 0.02, 0.94 / n_insets - 0.02, 0.16])
        c_ctx = context[context["country"] == country]
        c_gdf = gdf[gdf["country"] == country]
        rrm.plot_layers(iax, c_ctx, c_gdf, label=False)
        minx, miny, maxx, maxy = c_ctx.iloc[0]["geometry"].bounds
        pad_x, pad_y = (maxx - minx) * 0.15 + 1e-3, (maxy - miny) * 0.15 + 1e-3
        iax.set_xlim(minx - pad_x, maxx + pad_x)
        iax.set_ylim(miny - pad_y, maxy + pad_y)
        iax.set_title(rrm.display_name(country), fontsize=8)
        iax.set_axis_off()

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}  ({len(gdf)} polygons"
          f"{', insets: ' + ', '.join(small) if small else ''})")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--out-suffix", default="",
                     help="matches the --out-suffix used in climate_kmeans_clustering.py")
    args = ap.parse_args()

    out_dir = f"figures/climate_kmeans/{args.region.replace(' ', '_')}{args.out_suffix}"
    clusters_csv = f"{out_dir}/province_clusters.csv"
    prov = pd.read_csv(clusters_csv)
    k = prov["cluster"].nunique()

    adm1 = load_adm1_names()
    prov = add_boundaries(prov, adm1)
    prov["color"] = prov["cluster"].apply(lambda c: CLUSTER_COLORS[c % len(CLUSTER_COLORS)])

    n_check = (prov["match"] == "CHECK").sum()
    if n_check:
        print(f"  note: {n_check} province(s) matched with low confidence (CHECK) - "
              f"verify boundary_name in the output if a province looks misplaced")

    render(args.region, prov, k, f"{out_dir}/cluster_map.png")


if __name__ == "__main__":
    main()
