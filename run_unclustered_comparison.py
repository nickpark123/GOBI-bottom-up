"""
For every FAILING composite cluster (passes=False in gobi_with_clusters_results.csv),
run the same 16-lag-combo GOBI individually on each of its member provinces -
i.e. "what would this province's own best S(k) have been if it had never
been pooled into a cluster." Comparison only - these provinces were never
individually tested before since they passed the climate clustering filter.

Usage:
    python run_unclustered_comparison.py

Writes:
    figures/gobi_unclustered_comparison.csv - one row per member province of
        a failing cluster, with its own individually-tested best_sk
"""
import os
import glob
import multiprocessing as mp

import pandas as pd

from sk_lag_analysis import get_province_df
from run_gobi_with_clusters import run_unit_safe

REGION_DIR = {"Central America": "Central_America", "Pacific": "Pacific",
              "South America": "South_America", "Southeast Asia": "Southeast_Asia"}


def find_country_csv(region, country):
    matches = glob.glob(f"Time_series/{region}/{country}/data.csv")
    return matches[0] if matches else None


def gather_member_province_tasks():
    results = pd.read_csv("figures/gobi_with_clusters_results.csv")
    failing_clusters = results[(results.unit_type == "cluster") & (~results.passes)]

    tasks = []
    for _, r in failing_clusters.iterrows():
        cluster_id = int(r.label.replace("cluster_", ""))
        region_dir = REGION_DIR[r.region]
        ac = pd.read_csv(f"figures/climate_kmeans_percountry/{region_dir}/anomaly_clusters.csv")
        provs = ac[(ac.country == r.country) & (ac.cluster == cluster_id)]["province"].tolist()
        csv_path = find_country_csv(r.region, r.country)
        if csv_path is None:
            continue
        for p in provs:
            try:
                df = get_province_df(csv_path, p)
            except Exception as e:
                print(f"  skip {r.country}/{p}: {e}")
                continue
            tasks.append(("province", r.region, r.country, p, df, 1, r.label, r.best_sk))
    return tasks


def main():
    tasks = gather_member_province_tasks()
    print(f"{len(tasks)} member provinces to individually GOBI-test\n")

    run_args = [t[:6] for t in tasks]
    meta = {(t[1], t[2], t[3]): (t[6], t[7]) for t in tasks}  # (region,country,province)->(cluster_label,cluster_sk)

    n_workers = max(1, os.cpu_count() - 1)
    with mp.Pool(n_workers) as pool:
        results = pool.map(run_unit_safe, run_args)
    results = [r for r in results if r is not None]

    rows = []
    for r in results:
        cluster_label, cluster_sk = meta[(r["region"], r["country"], r["label"])]
        rows.append({
            "region": r["region"], "country": r["country"], "cluster": cluster_label,
            "cluster_sk": cluster_sk, "province": r["label"], "province_sk": r["best_sk"],
        })
    out_df = pd.DataFrame(rows)
    out_df.to_csv("figures/gobi_unclustered_comparison.csv", index=False)
    print(f"\nwrote figures/gobi_unclustered_comparison.csv ({len(out_df)} rows)")


if __name__ == "__main__":
    main()
