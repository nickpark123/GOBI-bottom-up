"""
Export the two CSVs behind the climate clustering, for sharing outside the repo.

Neither existed as a file before this script. The filtered time series was
recomputed in memory on every run (climate_kmeans_clustering.get_segment_filtered_raw)
and never written out, and the clustering results were split across one
directory per region. Both are assembled here into one file each.

Writes to figures/clustering_export/:

  filtered_time_series.csv   every province-month that SURVIVED the segment
      filter and therefore fed the clustering - this is the actual input, not
      the raw download. The filter (segment_utils.best_segment, same rule the
      whole GOBI pipeline uses) splits each province at any gap > 3 months,
      then keeps the most recent segment having >= 24 months of data AND
      >= 100 total dengue cases; provinces with no qualifying segment are
      dropped entirely. Units are given both as stored and as used:
      tmean is Kelvin, tmean_C Celsius; total_prec is meters, rain_mm
      millimeters. in_cluster_window marks the rows inside the country's
      shared clustering window (clustering uses only those).

  clustering_summary.csv     one row per province that passed the filter:
      its status (clustered / not clustered), cluster id, correlation with
      its cluster centroid, months used, its own date range, and the shared
      per-country window. Provinces marked "gappy" in province_status.csv
      passed the filter but were not clustered - too little overlap with
      their country's window, dropped as an outlier, or their country never
      had the >= 5 qualifying provinces the per-country clustering needs.

  cluster_summary.csv        one row per (country, cluster): size, member
      list, mean centroid correlation - the short version to read first.

Usage:
    python scripts/export_clustering_data.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from build_cluster_composite_series import build_country_window

REGIONS = ["Caribbean", "Central America", "East Asia", "Middle East",
           "North America", "Pacific", "South America", "South Asia",
           "Southeast Asia"]

OUT_DIR = "figures/clustering_export"


def region_dir(region):
    return f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"


def read_csv_or_none(path):
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
    return None if df.empty else df


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    series_parts, summary_rows, cluster_rows = [], [], []

    for region in REGIONS:
        raw = get_segment_filtered_raw(load_region_data(region))
        if raw.empty:
            print(f"{region}: no provinces passed the segment filter")
            continue
        raw = raw.assign(date=pd.to_datetime(raw["date"]))

        clusters = read_csv_or_none(f"{region_dir(region)}/anomaly_clusters.csv")
        status = read_csv_or_none(f"{region_dir(region)}/province_status.csv")

        # one shared window per country, recomputed the same way the
        # clustering did (a pure function of the filtered frame)
        windows = {}
        for country in raw["country"].unique():
            try:
                windows[country] = build_country_window(raw, country)
            except Exception:
                windows[country] = (pd.NaT, pd.NaT)

        cl_lookup = {}
        if clusters is not None:
            cl_lookup = {(r.country, r.province): (int(r.cluster), r.n_obs,
                                                   r.corr_with_centroid)
                         for r in clusters.itertuples(index=False)}
        st_lookup = {}
        if status is not None:
            st_lookup = {(r.country, r.province): r.status
                         for r in status.itertuples(index=False)}

        df = raw.copy()
        df["region"] = region
        df["tmean_C"] = df["tmean"] - 273.15
        df["rain_mm"] = df["total_prec"] * 1000.0
        keys = list(zip(df["country"], df["province"]))
        df["cluster"] = [cl_lookup.get(k, (pd.NA,))[0] if k in cl_lookup else pd.NA
                         for k in keys]
        df["clustered"] = [k in cl_lookup for k in keys]
        ws = [windows.get(c, (pd.NaT, pd.NaT)) for c in df["country"]]
        w_start = pd.to_datetime([w[0] for w in ws])
        w_end = pd.to_datetime([w[1] for w in ws])
        df["in_cluster_window"] = (df["date"] >= w_start) & (df["date"] <= w_end)

        series_parts.append(df[[
            "region", "country", "province", "date", "year", "month",
            "total_cases", "tmean", "tmean_C", "total_prec", "rain_mm",
            "clustered", "cluster", "in_cluster_window"]])

        for (country, province), g in raw.groupby(["country", "province"]):
            key = (country, province)
            cid, n_obs, corr = cl_lookup.get(key, (pd.NA, pd.NA, pd.NA))
            ws_, we_ = windows.get(country, (pd.NaT, pd.NaT))
            summary_rows.append({
                "region": region, "country": country, "province": province,
                "status": st_lookup.get(key, "clustered" if key in cl_lookup
                                        else "not_clustered"),
                "clustered": key in cl_lookup,
                "cluster": cid,
                "corr_with_centroid": corr,
                "months_used_in_clustering": n_obs,
                "months_passing_filter": len(g),
                "series_start": g["date"].min().date(),
                "series_end": g["date"].max().date(),
                "total_cases": int(g["total_cases"].sum()),
                "country_window_start": ws_.date() if pd.notna(ws_) else "",
                "country_window_end": we_.date() if pd.notna(we_) else "",
            })

        if clusters is not None:
            for (country, cid), g in clusters.groupby(["country", "cluster"]):
                cluster_rows.append({
                    "region": region, "country": country, "cluster": int(cid),
                    "n_provinces": len(g),
                    "provinces": ";".join(sorted(g["province"])),
                    "mean_corr_with_centroid": g["corr_with_centroid"].mean(),
                    "min_corr_with_centroid": g["corr_with_centroid"].min(),
                    "months_used": int(g["n_obs"].iloc[0]),
                })
        print(f"{region}: {raw['province'].nunique()} provinces passed the filter, "
              f"{len(cl_lookup)} clustered")

    series = pd.concat(series_parts, ignore_index=True).sort_values(
        ["region", "country", "province", "date"])
    summary = pd.DataFrame(summary_rows).sort_values(
        ["region", "country", "province"])
    cluster_sum = pd.DataFrame(cluster_rows).sort_values(
        ["region", "country", "cluster"])

    for name, df in [("filtered_time_series.csv", series),
                     ("clustering_summary.csv", summary),
                     ("cluster_summary.csv", cluster_sum)]:
        path = os.path.join(OUT_DIR, name)
        df.to_csv(path, index=False)
        print(f"\nwrote {path}  ({len(df):,} rows)")

    print(f"\nprovinces passing the filter : {len(summary):,}")
    print(f"  clustered                  : {int(summary['clustered'].sum()):,}")
    print(f"  not clustered              : {int((~summary['clustered']).sum()):,}")
    print(f"clusters                     : {len(cluster_sum):,}")
    print(f"countries                    : {summary['country'].nunique()}")


if __name__ == "__main__":
    main()
