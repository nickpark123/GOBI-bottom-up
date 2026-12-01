"""
Alternative to build_cluster_composite_series.py's area-weighted averaging:
instead of collapsing a cluster's N provinces down to one rain value and one
temp value per month, keep each province's own rain/temp as SEPARATE driver
columns (2N drivers total) against the cluster's summed case series. GOBI's
incremental method then compares ALL of a cluster's rain/temp points against
each other at every time step, rather than averaging them away first.

Only tractable for small clusters: GOBI's sign-combo count is 2^D where
D = 2*N, so N=3 -> 64 combos, N=4 -> 256, N=5 -> 1024 (already thin).
--max-provinces caps which clusters get built (default 4).

Usage:
    python scripts/build_cluster_multivariate_series.py "South America"
    python scripts/build_cluster_multivariate_series.py "South America" --max-provinces 3

Reads figures/climate_kmeans_percountry/<Region>[_gapstat]/anomaly_clusters.csv
Writes figures/climate_kmeans_percountry/<Region>[_gapstat]/multivariate/<country>_cluster<id>.csv
    columns: date, rain_1..rain_N, temp_1..temp_N, cases_sum
Also writes a manifest CSV listing every cluster built, its province order
(so column index -> province name is recoverable), and clusters skipped for
being too large.
"""
import argparse
import os

import pandas as pd

from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from build_cluster_composite_series import build_country_window


def build_multivariate(region, k_method="elbow", max_provinces=4):
    out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
    if k_method == "gap":
        out_dir += "_gapstat"
    mv_dir = os.path.join(out_dir, "multivariate")
    os.makedirs(mv_dir, exist_ok=True)

    try:
        clusters = pd.read_csv(f"{out_dir}/anomaly_clusters.csv")
    except pd.errors.EmptyDataError:
        clusters = pd.DataFrame(columns=["country", "province", "n_obs", "cluster", "corr_with_centroid"])
    if clusters.empty:
        print(f"no clustered provinces in {out_dir}/anomaly_clusters.csv - nothing to build")
        pd.DataFrame(columns=["country", "cluster", "n_provinces", "provinces", "built", "out_path"]).to_csv(
            os.path.join(mv_dir, "manifest.csv"), index=False)
        return

    raw = get_segment_filtered_raw(load_region_data(region))
    raw = raw.assign(date=pd.to_datetime(raw["date"]))

    manifest = []
    for country in sorted(clusters["country"].unique()):
        os_, oe_ = build_country_window(raw, country)
        full_range = pd.date_range(os_, oe_, freq="MS")

        for cluster_id in sorted(clusters[clusters["country"] == country]["cluster"].unique()):
            provinces = sorted(clusters[(clusters["country"] == country) &
                                         (clusters["cluster"] == cluster_id)]["province"].tolist())
            n = len(provinces)
            row = {"country": country, "cluster": int(cluster_id), "n_provinces": n,
                   "provinces": ";".join(provinces), "built": False, "out_path": ""}

            if n > max_provinces:
                manifest.append(row)
                continue

            sub = raw[(raw["country"] == country) & (raw["province"].isin(provinces)) &
                      (raw["date"] >= os_) & (raw["date"] <= oe_)]
            by_prov = {p: g.drop_duplicates(subset="date").set_index("date")
                            .reindex(full_range)[["tmean", "total_prec", "total_cases"]]
                       for p, g in sub.groupby("province")}

            wide = pd.DataFrame(index=full_range)
            for i, p in enumerate(provinces, start=1):
                g = by_prov.get(p)
                if g is None:
                    g = pd.DataFrame(index=full_range, columns=["tmean", "total_prec", "total_cases"])
                wide[f"rain_{i}"] = (g["total_prec"] * 1000.0).interpolate()
                wide[f"temp_{i}"] = (g["tmean"] - 273.15).interpolate()

            cases = pd.DataFrame({p: by_prov.get(p, pd.DataFrame(index=full_range,
                                   columns=["total_cases"]))["total_cases"] for p in provinces})
            wide["cases_sum"] = cases.sum(axis=1, min_count=1).interpolate()

            wide = wide.dropna()
            if wide.empty:
                manifest.append(row)
                continue

            out_name = f"{country.replace(' ', '_')}_cluster{cluster_id}.csv"
            out_path = os.path.join(mv_dir, out_name)
            wide.reset_index().rename(columns={"index": "date"}).to_csv(out_path, index=False)

            row["built"] = True
            row["out_path"] = out_path
            manifest.append(row)

    man_df = pd.DataFrame(manifest)
    man_df.to_csv(os.path.join(mv_dir, "manifest.csv"), index=False)
    n_built = man_df["built"].sum() if len(man_df) else 0
    print(f"wrote {n_built} multivariate cluster series to {mv_dir} "
          f"({len(man_df) - n_built} skipped: too large or empty)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow")
    ap.add_argument("--max-provinces", type=int, default=4,
                     help="skip clusters larger than this (2^(2N) sign combos blow up fast)")
    args = ap.parse_args()
    build_multivariate(args.region, args.k_method, args.max_provinces)


if __name__ == "__main__":
    main()
