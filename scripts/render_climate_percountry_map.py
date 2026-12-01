"""
Render maps from climate_kmeans_percountry_anomaly.py's anomaly_clusters.csv -
either one zoomed-in map per country, or one combined map of the whole region
(all countries in one figure, like the region-wide clustering maps). Cluster
numbers are NOT comparable across countries (each was clustered
independently). Per-country maps reuse the small CLUSTER_COLORS palette per
country (fine there, since only one country's legend is ever shown at once);
the combined map instead gives every (country, cluster) pair its own color
(see assign_combined_colors) so two unrelated countries' clusters never look
like the same region just from sharing a color by coincidence.

Usage:
    python scripts/render_climate_percountry_map.py "Southeast Asia"
    python scripts/render_climate_percountry_map.py "Southeast Asia" --combined-only

Reads figures/climate_kmeans_percountry/<Region>/anomaly_clusters.csv

Writes figures/climate_kmeans_percountry/<Region>/<Country>_map.png (one per country)
   and figures/climate_kmeans_percountry/<Region>/combined_map.png
"""
import argparse
import colorsys
import os

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from build_map_data import ISO3, load_adm1_names, add_boundaries
from climate_kmeans_clustering import load_region_data
import render_regulation_maps as rrm

CLUSTER_COLORS = ["#4a7fb5", "#d9433f", "#4a9e5c", "#e8a13a",
                  "#7b52ab", "#3fb8c9", "#c9527b", "#8c8c3f"]
GAPPY_COLOR = "#bdbdbd"  # passes the 24-month filter but has 1+ missing months -
                          # not clustered, not interpolated, shown grey
                          # (provinces with no data / failing the filter stay
                          # white via the context layer - never appear here at all)


def _distinct_color(i, total):
    """evenly spaced hues guarantee a fixed minimum gap between EVERY pair of
    colors used (1/total of the color wheel) - unlike golden-ratio stepping,
    which is only low-discrepancy on average and can still land two
    unrelated indices' hues close together by coincidence (this happened in
    practice: two indices 12 degrees apart both rendered as near-identical
    green). Brightness alternates between neighboring indices too, so even
    adjacent, similar hues also differ in lightness. Darker/more saturated
    than a pure hue wheel per user request."""
    hue = (i / total) if total else 0.0
    value = 0.62 if i % 2 == 0 else 0.80
    r, g, b = colorsys.hsv_to_rgb(hue, 0.72, value)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def assign_combined_colors(prov):
    """cluster numbers aren't comparable across countries (each was clustered
    independently), so reusing CLUSTER_COLORS per country (restarting at
    color 0 every time) makes same-colored clusters in different countries
    look related on the combined map when they aren't. Here every
    (country, cluster) pair across the whole region gets its own color,
    never repeated between two different countries."""
    prov = prov.copy()
    pairs = sorted(set(map(tuple, prov.loc[prov["cluster"] >= 0, ["country", "cluster"]].values)))
    total = len(pairs)
    color_map = {pair: _distinct_color(i, total) for i, pair in enumerate(pairs)}
    prov["combined_color"] = [
        color_map.get((r.country, r.cluster), GAPPY_COLOR) if r.cluster >= 0 else GAPPY_COLOR
        for r in prov.itertuples()
    ]
    return prov


def load_province_table(out_dir):
    """merges anomaly_clusters.csv (clustered provinces, real cluster labels)
    with province_status.csv (adds "gappy" provinces with no cluster) into one
    table with a "color" column ready for rendering."""
    try:
        clustered = pd.read_csv(f"{out_dir}/anomaly_clusters.csv")
    except pd.errors.EmptyDataError:
        clustered = pd.DataFrame(columns=["country", "province", "n_obs", "cluster", "corr_with_centroid"])
    clustered["color"] = clustered["cluster"].apply(lambda c: CLUSTER_COLORS[c % len(CLUSTER_COLORS)])

    status = pd.read_csv(f"{out_dir}/province_status.csv")
    gappy = status[status["status"] == "gappy"][["country", "province"]].copy()
    gappy["cluster"] = -1
    gappy["color"] = GAPPY_COLOR

    return pd.concat([clustered, gappy], ignore_index=True)


def build_gdf_clusters(prov, color_col="color"):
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
                "color": r[color_col], "is_adm0": r["boundary_name"].endswith(" ADM0"),
                "geometry": geom,
            })
    if not rows:
        return gpd.GeoDataFrame(columns=["country", "province", "color", "is_adm0", "geometry"],
                                 geometry="geometry", crs="EPSG:4326")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def render_country(country, prov, out_path):
    k = prov[prov["cluster"] >= 0]["cluster"].nunique()
    n_gappy = (prov["cluster"] == -1).sum()
    gdf = build_gdf_clusters(prov)
    if gdf.empty:
        print(f"  {country}: no plottable geometry - skipped")
        return None

    iso = ISO3.get(country)
    adm0_geoms = rrm.load_country_geoms(iso)
    adm0 = adm0_geoms.get(f"{iso} ADM0")
    context = gpd.GeoDataFrame([{"country": country, "geometry": adm0}], crs="EPSG:4326") \
        if adm0 is not None else gpd.GeoDataFrame([], columns=["country", "geometry"], crs="EPSG:4326")

    fig, ax = plt.subplots(figsize=(8, 8))
    rrm.plot_layers(ax, context, gdf, label=False)
    ax.set_title(f"{rrm.display_name(country)}: anomaly clusters (k={k})", fontsize=14)
    ax.set_axis_off()

    bounds_geom = adm0 if adm0 is not None else gdf.unary_union
    minx, miny, maxx, maxy = bounds_geom.bounds
    pad_x, pad_y = (maxx - minx) * 0.08 + 1e-3, (maxy - miny) * 0.08 + 1e-3
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)

    handles = [plt.Rectangle((0, 0), 1, 1, color=CLUSTER_COLORS[c % len(CLUSTER_COLORS)],
                              label=f"cluster {c}") for c in range(k)]
    if n_gappy:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=GAPPY_COLOR,
                                      label=f"gappy data ({n_gappy})"))
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.9)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}  ({len(gdf)} polygons)")
    return out_path


def render_combined(region, prov, all_countries, out_path):
    """all countries in one figure, like the region-wide clustering maps -
    context outline for every country in the region (including ones skipped
    from clustering, e.g. too few provinces), clustered countries filled in,
    each cycling its own color palette from 0."""
    context_df = pd.DataFrame({"country": sorted(all_countries)})
    context = rrm.build_context_gdf(context_df)
    prov = assign_combined_colors(prov)
    gdf = build_gdf_clusters(prov, color_col="combined_color")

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
    main_gdf = gdf[~gdf["country"].isin(small)] if len(gdf) else gdf
    rrm.plot_layers(ax, main_context, main_gdf)
    ax.set_title(f"{region}: per-country anomaly clusters\n"
                 f"grey = has gaps, white = not enough data",
                 fontsize=13)
    ax.set_axis_off()

    for i, country in enumerate(small):
        left = 0.03 + i * (0.94 / n_insets)
        iax = fig.add_axes([left, 0.02, 0.94 / n_insets - 0.02, 0.16])
        c_ctx = context[context["country"] == country]
        c_gdf = gdf[gdf["country"] == country] if len(gdf) else gdf
        rrm.plot_layers(iax, c_ctx, c_gdf, label=False)
        minx, miny, maxx, maxy = c_ctx.iloc[0]["geometry"].bounds
        pad_x, pad_y = (maxx - minx) * 0.15 + 1e-3, (maxy - miny) * 0.15 + 1e-3
        iax.set_xlim(minx - pad_x, maxx + pad_x)
        iax.set_ylim(miny - pad_y, maxy + pad_y)
        iax.set_title(rrm.display_name(country), fontsize=8)
        iax.set_axis_off()

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}  ({len(gdf)} polygons, insets: "
          f"{', '.join(small) if small else 'none'})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "Southeast Asia" (quote it)')
    ap.add_argument("--combined-only", action="store_true",
                     help="skip the per-country maps, only render the combined one")
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow",
                     help="reads from the matching '_gapstat' output folder written by "
                          "climate_kmeans_percountry_anomaly.py --k-method gap")
    ap.add_argument("--features", choices=["anomaly", "raw"], default="anomaly",
                     help="reads from the matching '_rawstd' output folder written by "
                          "climate_kmeans_percountry_anomaly.py --features raw")
    args = ap.parse_args()

    out_dir = f"figures/climate_kmeans_percountry/{args.region.replace(' ', '_')}"
    if args.k_method == "gap":
        out_dir += "_gapstat"
    if args.features == "raw":
        out_dir += "_rawstd"
    prov = load_province_table(out_dir)

    adm1 = load_adm1_names()
    prov = add_boundaries(prov, adm1)

    n_check = (prov["match"] == "CHECK").sum()
    if n_check:
        print(f"note: {n_check} province(s) matched with low confidence (CHECK)")

    if not args.combined_only:
        for country in sorted(prov["country"].unique()):
            sub = prov[prov["country"] == country]
            out_path = f"{out_dir}/{country.replace(' ', '_').replace(chr(39), '')}_map.png"
            render_country(country, sub, out_path)

    raw = load_region_data(args.region)
    all_countries = raw["country"].unique()
    render_combined(args.region, prov, all_countries, f"{out_dir}/combined_map.png")


if __name__ == "__main__":
    main()
