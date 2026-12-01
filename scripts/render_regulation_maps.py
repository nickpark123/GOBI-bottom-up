"""
Draw the actual regulation-type map with matplotlib/geopandas, straight from
province_map.csv + the geoBoundaries geojson - no LLM step, no manual prompt.

For every province with a trustworthy boundary match (yes/adm0/likely/override
- not CHECK or missing), looks up its real polygon and fills it with its data
color. Country-level (ADM0) rows are drawn first as a base layer, then any
named provinces (ADM1) for that country are drawn on top, so "the rest of the
country" and "this specific tested province" both show correctly.

Usage:
    python scripts/render_regulation_maps.py "East Asia"
    python scripts/render_regulation_maps.py "East Asia" --rule both
    python scripts/render_regulation_maps.py --all

Writes into figures/regulation_maps/rendered/ (or regulation_maps_both_pass/
rendered/ for --rule both): one <Region>.png per region.
"""
import argparse
import json
import os

import geopandas as gpd
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import shape
from shapely.ops import unary_union

from build_map_data import BOUND_DIR, ISO3

MAP_DIRS = {"all_three": "figures/regulation_maps",
            "both": "figures/regulation_maps_both_pass"}
FILL = {"RED": "#d9433f", "BLUE": "#3d6fb4", "PURPLE": "#7b52ab",
        "GREEN": "#4a9e5c", "GREY": "#bdbdbd", "WHITE": "#ffffff"}
GOOD_MATCH = {"yes", "adm0", "likely", "override"}

# short, common display names - the raw country column is an official/legal
# name (e.g. LAO_PEOPLES_DEMOCRATIC_REPUBLIC) that's far too long to label a
# small country with on a crowded map
DISPLAY_NAME = {
    "LAO_PEOPLES_DEMOCRATIC_REPUBLIC": "Laos",
    "VIET_NAM": "Vietnam",
    "ANTIGUA_AND_BARBUDA": "Antigua & Barbuda",
    "DOMINICAN_REPUBLIC": "Dominican Rep.",
    "SAINT_BARTHELEMY": "St. Barthelemy",
    "SAUDI_ARABIA": "Saudi Arabia",
    "COSTA_RICA": "Costa Rica",
    "EL_SALVADOR": "El Salvador",
    "SRI_LANKA": "Sri Lanka",
    "NEW_CALEDONIA": "New Caledonia",
    "PUERTO_RICO": "Puerto Rico",
}


def display_name(country):
    return DISPLAY_NAME.get(country, country.replace("_", " ").title())


def load_country_geoms(iso):
    """boundary_name -> shapely geometry, for one country's ADM1 (if present)
    plus its ADM0 (whole-country outline, keyed 'ISO ADM0')."""
    geoms = {}
    adm1 = f"{BOUND_DIR}/geoBoundaries-{iso}-ADM1_simplified.geojson"
    if os.path.exists(adm1):
        gj = json.load(open(adm1))
        for ft in gj["features"]:
            geoms[ft["properties"]["shapeName"]] = shape(ft["geometry"])
    adm0 = f"{BOUND_DIR}/geoBoundaries-{iso}-ADM0_simplified.geojson"
    if os.path.exists(adm0):
        gj = json.load(open(adm0))
        geoms[f"{iso} ADM0"] = unary_union(
            [shape(ft["geometry"]) for ft in gj["features"]])
    return geoms


def build_context_gdf(region_df):
    """Every country in the region gets its ADM0 outline drawn, purely so it
    shows up on the map even if it has no tested provinces at all (e.g. Japan,
    where only Tokyo was tested and everything else would otherwise be a gap)."""
    rows = []
    for country in region_df["country"].unique():
        iso = ISO3.get(country)
        if iso is None:
            continue
        adm0 = f"{BOUND_DIR}/geoBoundaries-{iso}-ADM0_simplified.geojson"
        if not os.path.exists(adm0):
            continue
        gj = json.load(open(adm0))
        geom = unary_union([shape(ft["geometry"]) for ft in gj["features"]])
        rows.append({"country": country, "geometry": geom})
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def build_gdf(region_df):
    rows = []
    for country, iso in [(c, ISO3.get(c)) for c in region_df["country"].unique()]:
        if iso is None:
            continue
        geoms = load_country_geoms(iso)
        sub = region_df[region_df["country"] == country]
        for _, r in sub.iterrows():
            if r["match"] not in GOOD_MATCH:
                continue
            geom = geoms.get(r["boundary_name"])
            if geom is None:
                continue
            rows.append({
                "country": country, "province": r["province"],
                "color": FILL.get(r["color"], "#ffffff"),
                "is_adm0": r["boundary_name"].endswith(" ADM0"),
                "geometry": geom,
            })
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


SMALL_MAX_DIM = 1.0  # degrees - countries smaller than this get their own inset


def plot_layers(ax, context, gdf, label=True):
    if len(context):
        context.plot(ax=ax, color="#ffffff", edgecolor="#999999", linewidth=0.6)
    base = gdf[gdf["is_adm0"]]
    provs = gdf[~gdf["is_adm0"]]
    if len(base):
        base.plot(ax=ax, color=base["color"], edgecolor="#555555", linewidth=0.6)
    if len(provs):
        provs.plot(ax=ax, color=provs["color"], edgecolor="#555555", linewidth=0.4)
    if label:
        for _, r in context.iterrows():
            pt = r["geometry"].representative_point()  # guaranteed inside, unlike centroid
            ax.annotate(display_name(r["country"]), (pt.x, pt.y), ha="center", va="center",
                        fontsize=7, color="#222222",
                        path_effects=[pe.withStroke(linewidth=2, foreground="white")])


def render_region(region, prov_csv, out_dir):
    d = pd.read_csv(prov_csv)
    region_df = d[d["region"] == region]
    if region_df.empty:
        print(f"  no rows for region '{region}' in {prov_csv}")
        return None
    gdf = build_gdf(region_df)
    context = build_context_gdf(region_df)
    if gdf.empty and context.empty:
        print(f"  no plottable geometry for '{region}' (no boundary matches)")
        return None

    # countries too small to read on the main map get pulled into their own
    # zoomed inset panel instead of being left as an unreadable speck - the
    # main map keeps true relative scale, insets are just zoomed in more
    context = context.copy()
    context["max_dim"] = context["geometry"].apply(
        lambda g: max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1]))
    small = sorted(context[context["max_dim"] < SMALL_MAX_DIM]["country"])

    n_insets = len(small)
    fig = plt.figure(figsize=(10, 8 + (2.2 if n_insets else 0)))
    if n_insets:
        ax = fig.add_axes([0.05, 0.22, 0.9, 0.73])
    else:
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])

    main_context = context[~context["country"].isin(small)]
    plot_layers(ax, main_context, gdf[~gdf["country"].isin(small)])
    ax.set_title(region, fontsize=14)
    ax.set_axis_off()

    for i, country in enumerate(small):
        left = 0.03 + i * (0.94 / n_insets)
        iax = fig.add_axes([left, 0.02, 0.94 / n_insets - 0.02, 0.16])
        c_ctx = context[context["country"] == country]
        c_gdf = gdf[gdf["country"] == country]
        plot_layers(iax, c_ctx, c_gdf, label=False)
        minx, miny, maxx, maxy = c_ctx.iloc[0]["geometry"].bounds
        pad_x, pad_y = (maxx - minx) * 0.15 + 1e-3, (maxy - miny) * 0.15 + 1e-3
        iax.set_xlim(minx - pad_x, maxx + pad_x)
        iax.set_ylim(miny - pad_y, maxy + pad_y)
        iax.set_title(display_name(country), fontsize=8)
        iax.set_axis_off()

    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/{region.replace(' ', '_')}.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"  wrote {out_path}  ({len(gdf)} polygons"
          f"{', insets: ' + ', '.join(small) if small else ''})")
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", nargs="?", help='e.g. "East Asia" (quote it)')
    ap.add_argument("--all", action="store_true", help="render every region")
    ap.add_argument("--rule", choices=["all_three", "both"], default="all_three")
    args = ap.parse_args()

    map_dir = MAP_DIRS[args.rule]
    prov_csv = f"{map_dir}/province_map.csv"
    out_dir = f"{map_dir}/rendered"

    if args.all:
        regions = sorted(pd.read_csv(prov_csv)["region"].unique())
    elif args.region:
        regions = [args.region]
    else:
        ap.error("give a region name or pass --all")
        return

    for region in regions:
        print(f"{region}:")
        render_region(region, prov_csv, out_dir)


if __name__ == "__main__":
    main()
