"""
Run the same incremental GOBI S(k) lag analysis as sk_lag_analysis.py (16
temp/rain lag combos x 4 sign combos each, best final S(k), NO surrogate
significance testing yet) on top of the elbow-method climate clustering
results (deseasonalized + standardized rain/temp anomaly clustering, see
climate_kmeans_percountry_anomaly.py):

- Provinces that passed the pre-filter (segment_utils.best_segment) but were
  NOT part of any cluster (status == "gappy" in province_status.csv, e.g.
  too gappy within their country's shared window, dropped as an outlier, or
  their country never had >=5 qualifying provinces) are tested individually,
  exactly as sk_lag_analysis.py already does for every province.
- Provinces that WERE clustered are tested as one composite "province" per
  (country, cluster) instead of individually: rain and temp area-weighted-
  averaged across the cluster's members, dengue cases summed (see
  build_cluster_composite_series.py's docstring for why those specific
  aggregations, not e.g. averaging cases too), then run through the
  identical GOBI pipeline as any other province.

Reuses sk_lag_analysis.py's apply_lag/run_one_lag/get_province_df directly -
this is not a reimplementation of the GOBI math, just a different way of
assembling the input "province" series (one real province, or one weighted-
average composite of several).

Usage:
    python run_gobi_with_clusters.py

Reads:
    figures/climate_kmeans_percountry/<Region>/province_status.csv
    figures/climate_kmeans_percountry/<Region>/cluster_composite_series.csv
    Time_series/<Region>/<Country>/data.csv

Writes:
    figures/gobi_with_clusters_results.csv      - one row per tested unit
    figures/gobi_with_clusters_all_passing.csv  - every (lag,sign) combo
        clearing SK_THRESHOLD, for units that have one
"""
import glob
import os
import tempfile
import multiprocessing as mp

import numpy as np
import pandas as pd

from sk_lag_analysis import (
    apply_lag, run_one_lag, get_province_df,
    TEMP_LAGS, RAIN_LAGS, SIGN_LABELS, SK_THRESHOLD,
)

REGIONS = ["Caribbean", "Central America", "East Asia", "Middle East",
           "North America", "Pacific", "South America", "South Asia", "Southeast Asia"]

# k_min=120 in sk_lag_analysis.py is on INTERPOLATED time (time_interval=0.1,
# i.e. ~10x the real monthly points), so it needs ~12 real months, not 120 -
# this is just a small safety buffer above that, not a real constraint given
# every unit here already has >=24 months by construction (both the segment
# filter and the per-country cluster window require it).
MIN_MONTHS_SAFETY = 13


def composite_to_pipeline_df(sub):
    """cluster_composite_series.csv rows for one (country, cluster) -> the
    same y1_TMEAN (C) / y2_RAINFALL (mm) / y4_CASES format get_province_df
    produces for a real province - same unit conversions (temp_weighted_avg
    is still Kelvin, rain_weighted_avg is still meters, since those are
    plain area-weighted averages of the raw tmean/total_prec columns), same
    reindex-to-continuous-months + interpolate (any remaining short real
    gaps - months where every province in the cluster happened to be
    missing - get interpolated here rather than passed through as NaN,
    matching how get_province_df treats a real province's own segment)."""
    sub = sub.sort_values("date").copy()
    sub["date"] = pd.to_datetime(sub["date"])
    full_idx = pd.date_range(sub["date"].min(), sub["date"].max(), freq="MS")
    sub = sub.set_index("date").reindex(full_idx)
    return pd.DataFrame({
        "y1_TMEAN": sub["temp_weighted_avg"] - 273.15,
        "y2_RAINFALL": sub["rain_weighted_avg"] * 1000.0,
        "y4_CASES": sub["cases_sum"],
    }).interpolate().reset_index(drop=True)


def find_country_csv(region, country):
    matches = glob.glob(f"Time_series/{region}/{country}/data.csv")
    return matches[0] if matches else None


def gather_tasks(weighting="area", include_provinces=True):
    tasks = []  # (unit_type, region, country, label, df, n_provinces)
    comp_filename = "cluster_composite_series.csv" if weighting == "area" else "cluster_composite_series_plainavg.csv"

    for region in REGIONS:
        out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"

        if include_provinces:
            status_path = f"{out_dir}/province_status.csv"
            if os.path.exists(status_path):
                status = pd.read_csv(status_path)
                gappy = status[status["status"] == "gappy"]
                for _, row in gappy.iterrows():
                    country, province = row["country"], row["province"]
                    csv_path = find_country_csv(region, country)
                    if csv_path is None:
                        continue
                    try:
                        df = get_province_df(csv_path, province)
                    except Exception as e:
                        print(f"  skip [province] {region}/{country}/{province}: {e}")
                        continue
                    if len(df) < MIN_MONTHS_SAFETY:
                        continue
                    tasks.append(("province", region, country, province, df, 1))

        comp_path = f"{out_dir}/{comp_filename}"
        if not os.path.exists(comp_path):
            continue
        comp = pd.read_csv(comp_path)
        if comp.empty:
            continue
        for (country, cluster), sub in comp.groupby(["country", "cluster"]):
            df = composite_to_pipeline_df(sub)
            if len(df) < MIN_MONTHS_SAFETY:
                continue
            n_provinces = int(sub["n_provinces_total"].iloc[0])
            tasks.append(("cluster", region, country, f"cluster_{cluster}", df, n_provinces))

    return tasks


def run_unit(unit_type, region, country, label, df):
    best_sk, best_tlag, best_rlag, best_sign, best_thresh = -np.inf, None, None, None, None
    all_passing = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for tlag in TEMP_LAGS:
            for rlag in RAIN_LAGS:
                lag_dir = os.path.join(tmpdir, f"t{tlag}_r{rlag}")
                os.makedirs(lag_dir, exist_ok=True)
                try:
                    lagged_df = apply_lag(df, tlag, rlag)
                    sk_scores, s_threshold = run_one_lag(lagged_df, lag_dir)
                    for s, sk in enumerate(sk_scores):
                        if sk > best_sk:
                            best_sk, best_tlag, best_rlag = sk, tlag, rlag
                            best_sign, best_thresh = SIGN_LABELS[s], s_threshold
                        if sk > SK_THRESHOLD:
                            all_passing.append({"sk": sk, "tlag": tlag, "rlag": rlag,
                                                 "sign": SIGN_LABELS[s], "threshold": s_threshold})
                except Exception as e:
                    print(f"    lag ({tlag},{rlag}) failed for {country}/{label}: {e}")

    all_passing.sort(key=lambda x: x["sk"], reverse=True)
    return {
        "unit_type": unit_type, "region": region, "country": country, "label": label,
        "n_months": len(df), "best_sk": best_sk, "best_tlag": best_tlag,
        "best_rlag": best_rlag, "best_sign": best_sign, "s_threshold": best_thresh,
        "all_passing": all_passing,
    }


def run_unit_safe(args):
    unit_type, region, country, label, df, n_provinces = args
    try:
        r = run_unit(unit_type, region, country, label, df)
        r["n_provinces"] = n_provinces
        print(f"  done  [{unit_type:8s}] {country}/{label}  sk={r['best_sk']:.3f}  "
              f"lag=({r['best_tlag']},{r['best_rlag']})  sign={r['best_sign']}")
        return r
    except Exception as e:
        print(f"  fail  [{unit_type:8s}] {country}/{label}: {e}")
        return None


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--weighting", choices=["area", "plain"], default="area",
                     help="area (default): read cluster_composite_series.csv (area-weighted "
                          "rain/temp). plain: read cluster_composite_series_plainavg.csv "
                          "(unweighted average) instead - writes to separate output files "
                          "so it never overwrites the area-weighted results.")
    ap.add_argument("--clusters-only", action="store_true",
                     help="skip individual provinces (unaffected by --weighting) and only "
                          "recompute the cluster units - useful for a weighting comparison "
                          "without re-running the unchanged province units.")
    args = ap.parse_args()
    suffix = "" if args.weighting == "area" else "_plainavg"

    tasks = gather_tasks(weighting=args.weighting, include_provinces=not args.clusters_only)
    n_prov = sum(1 for t in tasks if t[0] == "province")
    n_clus = sum(1 for t in tasks if t[0] == "cluster")
    print(f"{len(tasks)} units to test: {n_prov} individual provinces, {n_clus} composite clusters")
    print(f"16 lag combos each = {len(tasks) * 16} total pipeline runs\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"running with {n_workers} parallel workers...\n")
    with mp.Pool(n_workers) as pool:
        all_results = pool.map(run_unit_safe, tasks)
    results = [r for r in all_results if r is not None]
    print(f"\n{len(results)}/{len(tasks)} units succeeded")

    os.makedirs("figures", exist_ok=True)

    rows = []
    for r in results:
        rows.append({
            "unit_type": r["unit_type"], "region": r["region"], "country": r["country"],
            "label": r["label"], "n_provinces": r["n_provinces"], "n_months": r["n_months"],
            "best_sk": r["best_sk"], "best_tlag": r["best_tlag"], "best_rlag": r["best_rlag"],
            "best_sign": r["best_sign"], "s_threshold": r["s_threshold"],
            "passes": bool(r["best_sk"] is not None and r["best_sk"] > SK_THRESHOLD),
        })
    out_df = pd.DataFrame(rows)
    out_path = f"figures/gobi_with_clusters_results{suffix}.csv"
    out_df.to_csv(out_path, index=False)
    print(f"wrote {out_path}")

    passing_rows = []
    for r in results:
        for c in r["all_passing"]:
            passing_rows.append({
                "unit_type": r["unit_type"], "region": r["region"], "country": r["country"],
                "label": r["label"], "n_provinces": r["n_provinces"],
                "sk": c["sk"], "tlag": c["tlag"], "rlag": c["rlag"],
                "sign": c["sign"], "s_threshold": c["threshold"],
            })
    all_passing_path = f"figures/gobi_with_clusters_all_passing{suffix}.csv"
    pd.DataFrame(passing_rows).to_csv(all_passing_path, index=False)
    print(f"wrote {all_passing_path}")

    if len(out_df):
        passing = out_df["passes"].sum()
        print(f"\nunits passing S(k) > {SK_THRESHOLD}: {passing}/{len(out_df)} ({passing/len(out_df):.1%})")
        print(out_df.groupby("unit_type")["passes"].agg(["sum", "count"]))


if __name__ == "__main__":
    main()
