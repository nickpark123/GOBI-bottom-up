"""
Build one composite rain/temp/case time series per (country, cluster), from
climate_kmeans_percountry_anomaly.py's cluster assignments - the input GOBI
would run on for a cluster instead of a single province, since an individual
province's signal can be too weak alone.

How each variable is combined across a cluster's provinces, per month:
  - rainfall: AREA-WEIGHTED AVERAGE. Rainfall (mm) is an intensity measured
    at each province, not a count - summing it across different provinces
    would just measure how many provinces are in the cluster, not how much
    it actually rained. Weighted by province area (not a plain average) so
    a large sparsely-covered province and a small densely-covered one
    contribute proportionally to how much of the cluster's area they are.
  - temperature: same reasoning, also AREA-WEIGHTED AVERAGE.
  - dengue cases: SUM. A case is a real, countable event (one person), so
    the cluster's total case count is a real physical quantity - totals of
    counts genuinely add up across provinces, unlike rain/temp intensities.

This uses raw (non-standardized, non-anomaly) monthly values - a different,
simpler design than an earlier "standardize each province then average"
idea discussed for this same purpose; superseded by this one.

Province areas come from the same geoBoundaries polygons used to render the
cluster maps (build_map_data/render_regulation_maps), reprojected to an
equal-area CRS (EPSG:6933) so the weights reflect real physical area, not
raw lat/lon degrees (which distort by latitude).

Usage:
    python scripts/build_cluster_composite_series.py "South America"
    python scripts/build_cluster_composite_series.py "South America" --k-method gap

Reads figures/climate_kmeans_percountry/<Region>[_gapstat]/anomaly_clusters.csv
Writes figures/climate_kmeans_percountry/<Region>[_gapstat]/cluster_composite_series.csv
    columns: country, cluster, date, rain_weighted_avg, temp_weighted_avg,
             cases_sum, n_provinces_rain, n_provinces_temp, n_provinces_cases,
             n_provinces_total
"""
import argparse

import geopandas as gpd
import pandas as pd

from build_map_data import ISO3, load_adm1_names, add_boundaries
from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from climate_kmeans_anomaly_clustering import province_windows
from climate_kmeans_percountry_anomaly import per_country_overlap, MIN_OVERLAP_MONTHS
import render_regulation_maps as rrm

AREA_CRS = "EPSG:6933"  # World Cylindrical Equal Area - real relative area, not lat/lon degrees


def compute_province_areas(provinces):
    """(country, province) -> area_km2, via the same boundary matching used
    to render the cluster maps. Provinces with no trustworthy match get NaN
    (handled by the caller - falls back to an unweighted contribution rather
    than dropping the province)."""
    prov_df = pd.DataFrame(provinces, columns=["country", "province"])
    adm1 = load_adm1_names()
    prov_df = add_boundaries(prov_df, adm1)

    areas = {}
    for country, iso in [(c, ISO3.get(c)) for c in prov_df["country"].unique()]:
        if iso is None:
            continue
        geoms = rrm.load_country_geoms(iso)
        sub = prov_df[prov_df["country"] == country]
        rows = []
        for _, r in sub.iterrows():
            if r["match"] not in rrm.GOOD_MATCH:
                continue
            geom = geoms.get(r["boundary_name"])
            if geom is None:
                continue
            rows.append({"province": r["province"], "geometry": geom})
        if not rows:
            continue
        gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(AREA_CRS)
        gdf["area_km2"] = gdf["geometry"].area / 1e6
        for _, r in gdf.iterrows():
            areas[(country, r["province"])] = r["area_km2"]
    return areas


def build_country_window(raw, country):
    """same overlap search climate_kmeans_percountry_anomaly.py used when
    clustering, recomputed here so the composite series covers the identical
    window - a pure function of the filtered raw data, so it's deterministic
    and reproduces the same (start, end) without needing to parse the text
    summary."""
    qualifying = {key for key in raw.groupby(["country", "province"]).groups}
    windows = province_windows(raw, qualifying)
    non_cl = windows[~windows["is_country_level"]]
    cdf = non_cl[non_cl["country"] == country]
    os_, oe_, om, kept, dropped = per_country_overlap(cdf)
    return os_, oe_


def build_composite(region, k_method="elbow", weighting="area"):
    out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
    if k_method == "gap":
        out_dir += "_gapstat"
    out_name = "cluster_composite_series.csv" if weighting == "area" else "cluster_composite_series_plainavg.csv"

    try:
        clusters = pd.read_csv(f"{out_dir}/anomaly_clusters.csv")
    except pd.errors.EmptyDataError:
        clusters = pd.DataFrame(columns=["country", "province", "n_obs", "cluster", "corr_with_centroid"])
    if clusters.empty:
        print(f"no clustered provinces in {out_dir}/anomaly_clusters.csv - nothing to build")
        pd.DataFrame(columns=["country", "cluster", "date", "rain_weighted_avg", "temp_weighted_avg",
                               "cases_sum", "n_provinces_rain", "n_provinces_temp",
                               "n_provinces_cases", "n_provinces_total"]).to_csv(
            f"{out_dir}/{out_name}", index=False)
        return

    raw = get_segment_filtered_raw(load_region_data(region))
    raw = raw.assign(date=pd.to_datetime(raw["date"]))

    if weighting == "area":
        areas = compute_province_areas(list(clusters[["country", "province"]].itertuples(index=False, name=None)))
        n_no_match = sum(1 for c, p in clusters[["country", "province"]].itertuples(index=False, name=None)
                          if (c, p) not in areas)
        if n_no_match:
            print(f"note: {n_no_match} province(s) had no boundary match - falling back to an "
                  f"unweighted (equal) contribution for those specific provinces")
    else:
        areas = {}  # plain average - every province gets weight 1 regardless of area, see below

    rows = []
    for country in sorted(clusters["country"].unique()):
        os_, oe_ = build_country_window(raw, country)
        full_range = pd.date_range(os_, oe_, freq="MS")

        for cluster_id in sorted(clusters[clusters["country"] == country]["cluster"].unique()):
            provinces = clusters[(clusters["country"] == country) &
                                  (clusters["cluster"] == cluster_id)]["province"].tolist()
            if weighting == "area":
                prov_areas = {p: areas.get((country, p)) for p in provinces}
                known = [a for a in prov_areas.values() if a is not None and not pd.isna(a)]
                fallback_weight = (sum(known) / len(known)) if known else 1.0
                weights = {p: (a if (a is not None and not pd.isna(a)) else fallback_weight)
                           for p, a in prov_areas.items()}
            else:
                weights = {p: 1.0 for p in provinces}  # plain average - every province counts equally

            sub = raw[(raw["country"] == country) & (raw["province"].isin(provinces)) &
                      (raw["date"] >= os_) & (raw["date"] <= oe_)]
            by_prov = {p: g.drop_duplicates(subset="date").set_index("date")
                            .reindex(full_range)
                       for p, g in sub.groupby("province")}

            for month in full_range:
                rain_terms, temp_terms, case_terms = [], [], []
                for p in provinces:
                    g = by_prov.get(p)
                    if g is None or month not in g.index:
                        continue
                    row = g.loc[month]
                    if pd.notna(row["total_prec"]):
                        rain_terms.append((weights[p], row["total_prec"]))
                    if pd.notna(row["tmean"]):
                        temp_terms.append((weights[p], row["tmean"]))
                    if pd.notna(row["total_cases"]):
                        case_terms.append(row["total_cases"])

                rain_avg = (sum(w * v for w, v in rain_terms) / sum(w for w, v in rain_terms)
                            if rain_terms else float("nan"))
                temp_avg = (sum(w * v for w, v in temp_terms) / sum(w for w, v in temp_terms)
                            if temp_terms else float("nan"))
                cases_sum = sum(case_terms) if case_terms else float("nan")

                rows.append({
                    "country": country, "cluster": int(cluster_id), "date": month.date(),
                    "rain_weighted_avg": rain_avg, "temp_weighted_avg": temp_avg,
                    "cases_sum": cases_sum,
                    "n_provinces_rain": len(rain_terms), "n_provinces_temp": len(temp_terms),
                    "n_provinces_cases": len(case_terms), "n_provinces_total": len(provinces),
                })

    out = pd.DataFrame(rows)
    out_path = f"{out_dir}/{out_name}"
    out.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(out)} rows, "
          f"{out[['country', 'cluster']].drop_duplicates().shape[0]} country-clusters)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow")
    ap.add_argument("--weighting", choices=["area", "plain"], default="area",
                     help="area (default): weight each province by its polygon area. "
                          "plain: unweighted average, every province counts equally.")
    args = ap.parse_args()
    build_composite(args.region, args.k_method, args.weighting)


if __name__ == "__main__":
    main()
