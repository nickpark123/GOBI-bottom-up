"""
Join every region's regulation-type map into one combined world map.

Reuses the boundary matches already computed in province_map.csv (by
build_map_data.py) - this script only draws. It intentionally avoids
geopandas/shapely (not installed in this environment) and instead parses
GeoJSON rings directly with the standard library + matplotlib, the same
approach as plotting/map_east_asia_regulation.py.

Draws a single full-world (equirectangular) map. Every country on earth is
drawn from a low-res basemap (figures/regulation_maps/boundaries/
world_countries.geojson, cached from johan/world.geo.json) so untested
countries still show up as plain white landmass instead of being cropped out
or looking indistinguishable from ocean. Tested countries are then redrawn on
top with the higher-res geoBoundaries geometry: colored where a regulation
type was assigned, grey where a province was tested but came back
conflicting/not significant.

Usage:
    python scripts/render_world_map.py
    python scripts/render_world_map.py --rule both
    python scripts/render_world_map.py --no-labels

Writes figures/regulation_maps/rendered/World.png (or
figures/regulation_maps_both_pass/rendered/World.png for --rule both).
"""
import argparse
import json
import os

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Polygon

MAP_DIRS = {"all_three": "figures/regulation_maps",
            "both": "figures/regulation_maps_both_pass",
            "presig": "figures/regulation_maps_presig"}
TITLES = {"all_three": "Global regulation-type map (all tested regions combined)",
          "both": "Global regulation-type map (all tested regions combined)",
          "presig": "Global regulation-type map: raw highest S(k) result, "
                    "before surrogate significance testing"}
FILL = {"RED": "#d9433f", "BLUE": "#3d6fb4", "PURPLE": "#7b52ab",
        "GREEN": "#4a9e5c", "GREY": "#bdbdbd", "WHITE": "#bdbdbd"}
NO_DATA_COLOR = "#ffffff"
GOOD_MATCH = {"yes", "adm0", "likely", "override"}

ISO3 = {
    "ANTIGUA_AND_BARBUDA": "ATG", "DOMINICAN_REPUBLIC": "DOM", "JAMAICA": "JAM",
    "PUERTO_RICO": "PRI", "SAINT_BARTHELEMY": "BLM", "BELIZE": "BLZ",
    "COSTA_RICA": "CRI", "EL_SALVADOR": "SLV", "GUATEMALA": "GTM",
    "HONDURAS": "HND", "PANAMA": "PAN", "CHINA": "CHN", "JAPAN": "JPN",
    "TAIWAN": "TWN", "SAUDI_ARABIA": "SAU", "MEXICO": "MEX", "AUSTRALIA": "AUS",
    "NEW_CALEDONIA": "NCL", "ARGENTINA": "ARG", "BOLIVIA": "BOL", "BRAZIL": "BRA",
    "COLOMBIA": "COL", "ECUADOR": "ECU", "PERU": "PER", "URUGUAY": "URY",
    "VENEZUELA": "VEN", "BANGLADESH": "BGD", "SRI_LANKA": "LKA",
    "CAMBODIA": "KHM", "INDONESIA": "IDN", "LAO_PEOPLES_DEMOCRATIC_REPUBLIC": "LAO",
    "MALAYSIA": "MYS", "PHILIPPINES": "PHL", "THAILAND": "THA", "VIET_NAM": "VNM",
}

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

WORLD_BOUNDS = (-169, 191, -58, 84)


def display_name(country):
    return DISPLAY_NAME.get(country, country.replace("_", " ").title())


def load_geojson(path):
    with open(path) as f:
        return json.load(f)


def geometry_rings(geometry):
    """Yield exterior coordinate rings from Polygon/MultiPolygon GeoJSON."""
    if geometry["type"] == "Polygon":
        polygons = [geometry["coordinates"]]
    elif geometry["type"] == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        return
    for polygon in polygons:
        if polygon:
            yield polygon[0]


def geometry_bounds(geometry):
    bounds = None
    for ring in geometry_rings(geometry):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        b = (min(xs), max(xs), min(ys), max(ys))
        bounds = b if bounds is None else (
            min(bounds[0], b[0]), max(bounds[1], b[1]),
            min(bounds[2], b[2]), max(bounds[3], b[3]),
        )
    return bounds


def union_bounds(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def draw_geometry(ax, geometry, *, facecolor, edgecolor="#555555", linewidth=0.4, zorder=1):
    for ring in geometry_rings(geometry):
        ax.add_patch(Polygon(ring, closed=True, facecolor=facecolor,
                              edgecolor=edgecolor, linewidth=linewidth, zorder=zorder))


def draw_world_basemap(ax, world_geojson):
    """Every country on earth, filled white, as context for untested areas."""
    for feature in world_geojson["features"]:
        draw_geometry(ax, feature["geometry"], facecolor=NO_DATA_COLOR,
                      edgecolor="#888888", linewidth=0.6, zorder=1)


def draw_country(ax, country, country_df, bound_dir):
    iso = ISO3.get(country)
    if iso is None:
        return None

    adm0_path = f"{bound_dir}/geoBoundaries-{iso}-ADM0_simplified.geojson"
    if not os.path.exists(adm0_path):
        return None
    adm0 = load_geojson(adm0_path)

    # pure country-level rows (no real named provinces tested) fill the whole
    # outline with that single color; otherwise the outline is just context
    # (grey - tested country, no province-level color yet) and named
    # provinces are drawn on top from ADM1.
    pure = bool(country_df["is_country_level"].all())
    base_color = FILL["WHITE"]
    if pure and len(country_df) == 1:
        row = country_df.iloc[0]
        if row["match"] in GOOD_MATCH:
            base_color = FILL.get(row["color"], FILL["WHITE"])

    bounds = None
    for feature in adm0["features"]:
        draw_geometry(ax, feature["geometry"], facecolor=base_color,
                      edgecolor="#222222", linewidth=0.9, zorder=2)
        bounds = union_bounds(bounds, geometry_bounds(feature["geometry"]))

    if not pure:
        adm1_path = f"{bound_dir}/geoBoundaries-{iso}-ADM1_simplified.geojson"
        if os.path.exists(adm1_path):
            adm1 = load_geojson(adm1_path)
            by_name = {}
            for feature in adm1["features"]:
                by_name[feature["properties"].get("shapeName", "")] = feature
            for _, row in country_df.iterrows():
                if row["match"] not in GOOD_MATCH or row["is_country_level"]:
                    continue
                feature = by_name.get(row["boundary_name"])
                if feature is None:
                    continue
                draw_geometry(ax, feature["geometry"],
                              facecolor=FILL.get(row["color"], FILL["WHITE"]),
                              edgecolor="#444444", linewidth=0.5, zorder=3)

    return bounds


def configure_world_axis(ax, bounds=WORLD_BOUNDS):
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect(1)
    ax.set_facecolor("#EEF5F8")
    ax.set_axis_off()


def render_world(prov_csv, out_path, *, rule="all_three", labels=True):
    df = pd.read_csv(prov_csv, keep_default_na=False)
    # boundary GeoJSON is only cached under the strict-rule dir; both rules
    # describe the same countries/provinces, so share that cache either way.
    bound_dir = f"{MAP_DIRS['all_three']}/boundaries"
    world_geojson = load_geojson(f"{bound_dir}/world_countries.geojson")

    fig = plt.figure(figsize=(30, 15), facecolor="white")
    ax = fig.add_axes([0.02, 0.08, 0.96, 0.82])

    draw_world_basemap(ax, world_geojson)

    label_points = []
    for country in df["country"].unique():
        country_df = df[df["country"] == country]
        bounds = draw_country(ax, country, country_df, bound_dir)
        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            label_points.append((country, (xmin + xmax) / 2, (ymin + ymax) / 2))

    configure_world_axis(ax)

    if labels:
        for country, x, y in label_points:
            ax.annotate(display_name(country), (x, y), ha="center", va="center",
                        fontsize=7.5, color="#222222",
                        path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])

    fig.suptitle(TITLES[rule], fontsize=23, y=0.97)

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=FILL["RED"], edgecolor="#555", label="Rain +, Temp +"),
        plt.Rectangle((0, 0), 1, 1, facecolor=FILL["BLUE"], edgecolor="#555", label="Rain -, Temp +"),
        plt.Rectangle((0, 0), 1, 1, facecolor=FILL["PURPLE"], edgecolor="#555", label="Rain +, Temp -"),
        plt.Rectangle((0, 0), 1, 1, facecolor=FILL["GREEN"], edgecolor="#555", label="Rain -, Temp -"),
    ]
    # grey covers two cases: a province tested and found none/conflicting
    # (all_three, both), or - for presig, where every listed province is
    # "mapped" by construction - a province in a partially-tested country
    # that never had any (sign, lag) combo clear the S(k) threshold at all.
    grey_label = ("No S(k) combo passed threshold" if rule == "presig"
                  else "Tested, none / conflicting")
    legend_handles.append(
        plt.Rectangle((0, 0), 1, 1, facecolor=FILL["WHITE"], edgecolor="#555", label=grey_label))
    legend_handles.append(
        plt.Rectangle((0, 0), 1, 1, facecolor=NO_DATA_COLOR, edgecolor="#aaa",
                      label="No data / not tested"))
    fig.legend(handles=legend_handles, loc="lower center", ncol=len(legend_handles),
               frameon=False, fontsize=13)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def render_blank_world(out_path):
    """Just the basemap: every country outlined, none of them filled with data."""
    bound_dir = f"{MAP_DIRS['all_three']}/boundaries"
    world_geojson = load_geojson(f"{bound_dir}/world_countries.geojson")

    fig = plt.figure(figsize=(30, 15), facecolor="white")
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.9])
    draw_world_basemap(ax, world_geojson)
    configure_world_axis(ax)
    fig.suptitle("World map", fontsize=23, y=0.96)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rule", choices=["all_three", "both", "presig"], default="all_three")
    ap.add_argument("--no-labels", action="store_true")
    ap.add_argument("--blank", action="store_true", help="draw an empty world basemap, no data")
    args = ap.parse_args()

    if args.blank:
        render_blank_world("figures/regulation_maps/rendered/World_blank.png")
        return

    map_dir = MAP_DIRS[args.rule]
    prov_csv = f"{map_dir}/province_map.csv"
    out_path = f"{map_dir}/rendered/World.png"
    render_world(prov_csv, out_path, rule=args.rule, labels=not args.no_labels)


if __name__ == "__main__":
    main()
