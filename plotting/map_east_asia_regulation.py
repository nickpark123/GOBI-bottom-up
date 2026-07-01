#!/usr/bin/env python3
"""Map strict surrogate-tested regulation types for East Asia.

A region receives a regulation type only when the same sign passes all three
shuffle tests (rain, temperature, and both). If multiple signs pass all three,
the region is shown as conflicting. Tested regions with no such sign are shown
as non-significant.

Administrative boundaries are downloaded from geoBoundaries and cached under
figures/regulation_maps/boundaries. The plotting code intentionally uses only
the Python standard library plus pandas and matplotlib.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch, Polygon


RESULTS_DIR = Path("figures/surrogate_results/East_Asia")
OUTPUT_DIR = Path("figures/regulation_maps")
BOUNDARY_DIR = OUTPUT_DIR / "boundaries"

COUNTRIES = {
    "CHINA": "CHN",
    "JAPAN": "JPN",
    "TAIWAN": "TWN",
}

TYPE_COLORS = {
    "(+,+)": "#0072B2",
    "(+,-)": "#D55E00",
    "(-,+)": "#009E73",
    "(-,-)": "#CC79A7",
}
NO_SIGNIFICANT = "#D9D9D9"
CONFLICTING = "#777777"
UNTESTED = "#FAFAFA"

DISPLAY_NAMES = {
    "(+,+)": "Temperature +, rainfall +",
    "(+,-)": "Temperature +, rainfall −",
    "(-,+)": "Temperature −, rainfall +",
    "(-,-)": "Temperature −, rainfall −",
}

# Dataset names that differ from the geoBoundaries ADM1 shapeName.
NAME_ALIASES = {
    # The current CHN boundary file labels Guangdong as "Guangzhou Province".
    ("CHN", "GUANGDONG SHENG"): "GUANGZHOU PROVINCE",
    ("TWN", "KAOHSIUNG CITY"): "KAOHSIUNG",
    ("TWN", "PINGTUNG COUNTY"): "PINGTUNG COUNTY",
    ("TWN", "TAINAN CITY"): "TAINAN",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DIR / "east_asia_strict_regulation_types.png",
        help="Output PNG path.",
    )
    parser.add_argument(
        "--dpi", type=int, default=220, help="PNG resolution (default: 220)."
    )
    return parser.parse_args()


def normalize_name(value: object) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"[^A-Za-z0-9]+", " ", text).strip().upper()
    return text


def strict_classifications() -> dict[str, dict[str, object]]:
    """Return country -> normalized province -> strict mapping information."""
    results: dict[str, dict[str, object]] = {}
    for path in sorted(RESULTS_DIR.glob("*.csv")):
        country = path.stem
        if country not in COUNTRIES:
            continue
        frame = pd.read_csv(path)
        required = {
            "province",
            "sign",
            "significant_rain",
            "significant_tmean",
            "significant_both",
        }
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")

        strict = frame[
            frame["significant_rain"].astype(bool)
            & frame["significant_tmean"].astype(bool)
            & frame["significant_both"].astype(bool)
        ]
        country_results: dict[str, object] = {}
        for province in frame["province"].dropna().unique():
            signs = sorted(
                strict.loc[strict["province"].eq(province), "sign"].dropna().unique()
            )
            if len(signs) == 1:
                status = signs[0]
            elif len(signs) > 1:
                status = "conflicting"
            else:
                status = "no_significant"
            country_results[normalize_name(province)] = {
                "original_name": province,
                "status": status,
                "strict_types": "|".join(signs),
            }
        results[country] = country_results
    return results


def fetch_json(url: str) -> object:
    request = Request(url, headers={"User-Agent": "GOBI-regulation-map/1.0"})
    with urlopen(request, timeout=90) as response:
        return json.load(response)


def load_boundary(iso3: str, level: str) -> dict:
    """Load a cached geoBoundary, downloading its simplified GeoJSON if needed."""
    BOUNDARY_DIR.mkdir(parents=True, exist_ok=True)
    geo_path = BOUNDARY_DIR / f"geoBoundaries-{iso3}-{level}_simplified.geojson"
    metadata_path = BOUNDARY_DIR / f"geoBoundaries-{iso3}-{level}-metadata.json"

    if not geo_path.exists():
        api_url = (
            f"https://www.geoboundaries.org/api/current/gbOpen/{iso3}/{level}/"
        )
        metadata = fetch_json(api_url)
        geometry = fetch_json(metadata["simplifiedGeometryGeoJSON"])
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        geo_path.write_text(
            json.dumps(geometry, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    with geo_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def geometry_rings(geometry: dict):
    """Yield exterior coordinate rings from Polygon or MultiPolygon GeoJSON."""
    if geometry["type"] == "Polygon":
        polygons = [geometry["coordinates"]]
    elif geometry["type"] == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        return
    for polygon in polygons:
        if polygon:
            yield polygon[0]


def draw_geometry(
    ax,
    geometry: dict,
    *,
    facecolor: str,
    edgecolor: str = "#555555",
    linewidth: float = 0.35,
    hatch: str | None = None,
    zorder: int = 1,
) -> None:
    for ring in geometry_rings(geometry):
        ax.add_patch(
            Polygon(
                ring,
                closed=True,
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                hatch=hatch,
                zorder=zorder,
            )
        )


def style_for(status: str) -> tuple[str, str | None]:
    if status in TYPE_COLORS:
        return TYPE_COLORS[status], None
    if status == "conflicting":
        return CONFLICTING, "////"
    if status == "no_significant":
        return NO_SIGNIFICANT, None
    return UNTESTED, None


def feature_name(feature: dict) -> str:
    properties = feature.get("properties", {})
    for key in ("shapeName", "name", "NAME_1", "NAME"):
        if properties.get(key):
            return normalize_name(properties[key])
    return ""


def national_result(
    country: str, country_results: dict[str, object]
) -> dict[str, object] | None:
    return country_results.get(normalize_name(country.replace("_", " ")))


def match_adm1(
    iso3: str, feature: dict, country_results: dict[str, object]
) -> tuple[dict[str, object] | None, str]:
    shape_name = feature_name(feature)
    for data_name, info in country_results.items():
        if data_name == normalize_name(COUNTRY_FROM_ISO[iso3]):
            continue
        target = NAME_ALIASES.get((iso3, data_name), data_name)
        if shape_name == normalize_name(target):
            return info, data_name
    return None, ""


COUNTRY_FROM_ISO = {iso: country.replace("_", " ") for country, iso in COUNTRIES.items()}


def draw_country(
    ax,
    *,
    country: str,
    iso3: str,
    classifications: dict[str, dict[str, object]],
    match_rows: list[dict[str, object]],
    show_labels: bool = True,
) -> None:
    adm0 = load_boundary(iso3, "ADM0")
    adm1 = load_boundary(iso3, "ADM1")
    country_results = classifications[country]
    aggregate = national_result(country, country_results)
    base_status = aggregate["status"] if aggregate else "untested"
    base_color, base_hatch = style_for(str(base_status))

    # Fill the complete ADM0 geometry first. This prevents coastline slivers
    # caused by simplified ADM1 polygons not meeting the outer border exactly.
    for feature in adm0["features"]:
        draw_geometry(
            ax,
            feature["geometry"],
            facecolor=base_color,
            edgecolor="#222222",
            linewidth=0.9,
            hatch=base_hatch,
            zorder=1,
        )

    # ADM1 polygons provide internal borders, inherit the national aggregate,
    # and override it wherever a subnational test result exists.
    matched_data_names: set[str] = set()
    for feature in adm1["features"]:
        match, data_name = match_adm1(iso3, feature, country_results)
        status = str(match["status"]) if match else str(base_status)
        color, hatch = style_for(status)
        draw_geometry(
            ax,
            feature["geometry"],
            facecolor=color,
            hatch=hatch,
            edgecolor="#666666",
            linewidth=0.32,
            zorder=3 if match else 2,
        )
        if match:
            matched_data_names.add(data_name)
            match_rows.append(
                {
                    "country": country,
                    "data_region": match["original_name"],
                    "boundary_region": feature_name(feature),
                    "status": status,
                    "strict_types": match["strict_types"],
                    "matched": True,
                }
            )

    # Redraw the country outline crisply over internal boundaries.
    for feature in adm0["features"]:
        draw_geometry(
            ax,
            feature["geometry"],
            facecolor="none",
            edgecolor="#111111",
            linewidth=1.25,
            zorder=5,
        )

    national_name = normalize_name(country.replace("_", " "))
    for data_name, info in country_results.items():
        if data_name == national_name:
            match_rows.append(
                {
                    "country": country,
                    "data_region": info["original_name"],
                    "boundary_region": "ADM0",
                    "status": info["status"],
                    "strict_types": info["strict_types"],
                    "matched": True,
                }
            )
        elif data_name not in matched_data_names:
            match_rows.append(
                {
                    "country": country,
                    "data_region": info["original_name"],
                    "boundary_region": "",
                    "status": info["status"],
                    "strict_types": info["strict_types"],
                    "matched": False,
                }
            )

    if show_labels:
        label_positions = {
            "CHINA": (102.5, 39.0),
            "JAPAN": (139.0, 38.0),
            "TAIWAN": (122.7, 24.0),
        }
        x, y = label_positions[country]
        ax.text(
            x,
            y,
            country.replace("_", " ").title(),
            fontsize=11,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=7,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.72,
            },
        )


def make_legend() -> list[Patch]:
    type_handles = [
        Patch(facecolor=color, edgecolor="#333333", label=DISPLAY_NAMES[sign])
        for sign, color in TYPE_COLORS.items()
    ]
    status_handles = [
        Patch(
            facecolor=CONFLICTING,
            edgecolor="#333333",
            hatch="////",
            label="Conflicting strict types",
        ),
        Patch(
            facecolor=NO_SIGNIFICANT,
            edgecolor="#333333",
            label="Tested; no strict type",
        ),
        Patch(
            facecolor=UNTESTED,
            edgecolor="#777777",
            label="Not tested at this level",
        ),
    ]
    # Matplotlib fills a multi-row legend by columns. Interleave the handles
    # so the first visual row contains all four types and the second all states.
    return (
        [type_handles[0], status_handles[0]]
        + [type_handles[1], status_handles[1]]
        + [type_handles[2], status_handles[2]]
        + [type_handles[3]]
    )


def configure_axis(
    ax,
    bounds: tuple[float, float, float, float],
    *,
    show_frame: bool = False,
) -> None:
    xmin, xmax, ymin, ymax = bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    midpoint_lat = (ymin + ymax) / 2
    ax.set_aspect(1 / max(0.25, math.cos(math.radians(midpoint_lat))))
    ax.set_facecolor("#EEF5F8")
    ax.set_xticks([])
    ax.set_yticks([])
    if show_frame:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color("#AAB7BF")
            spine.set_linewidth(0.9)
    else:
        for spine in ax.spines.values():
            spine.set_visible(False)


def main() -> None:
    args = parse_args()
    classifications = strict_classifications()
    match_rows: list[dict[str, object]] = []

    figure = plt.figure(figsize=(16, 9), facecolor="white")
    ax = figure.add_axes([0.035, 0.075, 0.93, 0.69])
    for country, iso3 in COUNTRIES.items():
        draw_country(
            ax,
            country=country,
            iso3=iso3,
            classifications=classifications,
            match_rows=match_rows,
        )
    configure_axis(ax, (72, 150, 17, 55))

    # Call out the few subnational units tested in the regional view.
    ax.annotate(
        "Guangdong  (+,+)",
        xy=(113.4, 23.2),
        xytext=(116.0, 20.4),
        fontsize=8.5,
        ha="left",
        arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.8},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2},
        zorder=8,
    )
    ax.annotate(
        "Tokyo\nno strict type",
        xy=(139.7, 35.7),
        xytext=(143.0, 33.0),
        fontsize=8,
        ha="left",
        arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.8},
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2},
        zorder=8,
    )

    # Taiwan is too small at the regional scale, so repeat it in a detail inset.
    inset = figure.add_axes([0.775, 0.43, 0.17, 0.29], facecolor="#EEF5F8")
    draw_country(
        inset,
        country="TAIWAN",
        iso3="TWN",
        classifications=classifications,
        match_rows=[],
        show_labels=False,
    )
    configure_axis(inset, (119.35, 122.25, 21.65, 25.65), show_frame=True)
    inset.set_title("Taiwan detail", fontsize=11, fontweight="bold", pad=6)
    inset.annotate(
        "Tainan",
        xy=(120.3, 23.0),
        xytext=(119.85, 23.25),
        fontsize=7,
        ha="right",
        arrowprops={"arrowstyle": "-", "lw": 0.55},
        zorder=8,
    )
    inset.annotate(
        "Kaohsiung",
        xy=(120.45, 22.75),
        xytext=(119.85, 22.85),
        fontsize=7,
        ha="right",
        arrowprops={"arrowstyle": "-", "lw": 0.55},
        zorder=8,
    )
    inset.annotate(
        "Pingtung",
        xy=(120.7, 22.35),
        xytext=(121.25, 22.1),
        fontsize=7,
        ha="left",
        arrowprops={"arrowstyle": "-", "lw": 0.55},
        zorder=8,
    )

    figure.suptitle(
        "Strict regulation types across East Asia",
        x=0.04,
        y=0.97,
        ha="left",
        fontsize=24,
        fontweight="bold",
    )
    figure.text(
        0.04,
        0.92,
        "A type is assigned only when rain, temperature, and joint shuffles are all significant.",
        ha="left",
        fontsize=13,
    )
    figure.legend(
        handles=make_legend(),
        loc="upper left",
        bbox_to_anchor=(0.035, 0.875),
        frameon=False,
        fontsize=9.5,
        ncol=4,
        columnspacing=1.7,
        handlelength=2.0,
        handleheight=1.05,
        labelspacing=0.7,
    )
    figure.text(
        0.04,
        0.035,
        "Administrative boundaries: geoBoundaries gbOpen. "
        "Subnational test results override national aggregate fills.",
        fontsize=8.5,
        color="#555555",
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight", facecolor="white")
    plt.close(figure)

    report_path = args.output.with_name("east_asia_boundary_matches.csv")
    pd.DataFrame(match_rows).drop_duplicates().to_csv(report_path, index=False)
    unmatched = [row for row in match_rows if not row["matched"]]
    print(f"Wrote {args.output}")
    print(f"Wrote {report_path}")
    if unmatched:
        print("Unmatched data regions:")
        for row in unmatched:
            print(f"  {row['country']}: {row['data_region']}")
    else:
        print("All tested national and subnational regions matched.")


if __name__ == "__main__":
    main()
