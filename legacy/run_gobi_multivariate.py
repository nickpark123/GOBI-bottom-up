"""
Alternative to run_gobi_with_clusters.py's area-weighted-average composite:
instead of collapsing a cluster's N provinces to one rain/temp series, run
GOBI directly on all N provinces' rain+temp as SEPARATE driver columns
(D = 2N) against the cluster's summed case series - so the incremental
comparison at each time step checks all provinces' points against each
other, not an averaged value. See build_cluster_multivariate_series.py for
how the wide per-cluster CSVs are built.

Only run on clusters with <=4 provinces (D<=8, 2^D<=256 sign combos) that
build_cluster_multivariate_series.py already produced - see that script's
docstring for why larger clusters aren't tractable this way.

Same 16 (tlag, rlag) lag sweep as sk_lag_analysis.py, but the lag is applied
UNIFORMLY across all provinces in a cluster (same physical delay assumption
for every rain_i / temp_i column), not swept per-province (which would be
combinatorially infeasible).

Usage:
    python run_gobi_multivariate.py

Reads:
    figures/climate_kmeans_percountry/<Region>/multivariate/manifest.csv
    figures/climate_kmeans_percountry/<Region>/multivariate/<country>_cluster<id>.csv

Writes:
    figures/gobi_multivariate_results.csv      - one row per tested cluster
    figures/gobi_multivariate_all_passing.csv  - every (lag,sign) combo
        clearing SK_THRESHOLD
"""
import glob
import os
import tempfile
import multiprocessing as mp

import numpy as np
import pandas as pd

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference

REGIONS = ["Caribbean", "Central America", "East Asia", "Middle East",
           "North America", "Pacific", "South America", "South Asia", "Southeast Asia"]

TYPE_SELF    = -1
K_MIN        = 120
TEMP_LAGS    = [0, 1, 2, 3]
RAIN_LAGS    = [0, 1, 2, 3]
SK_THRESHOLD = 0.85
# options.py hardcodes thres_R=0, so nothing in the existing pipeline
# filters out sign combos with near-zero realized pairs. That's harmless at
# D=2 (only 4 combos, each well-populated) but at D=6-8 (64-256 combos) most
# buckets are almost empty and default to a vacuous S=1.0 (see
# general_inference.compute_RDS_bottomup's "den==0 -> S=1.0" branch). MIN_R
# is our own floor requiring a combo to have actually matched a nontrivial
# fraction of pairs before its S(k) is treated as meaningful.
MIN_R        = 0.01


def apply_uniform_lag(df, n_provinces, tmean_lag, rain_lag):
    df = df.copy()
    for i in range(1, n_provinces + 1):
        if tmean_lag > 0:
            df[f"temp_{i}"] = df[f"temp_{i}"].shift(tmean_lag)
        if rain_lag > 0:
            df[f"rain_{i}"] = df[f"rain_{i}"].shift(rain_lag)
    df = df.iloc[max(tmean_lag, rain_lag):].reset_index(drop=True)
    return df


def run_one_lag(pipeline_df, n_provinces, tmpdir):
    D = 2 * n_provinces
    tmp_csv = os.path.join(tmpdir, "cluster.csv")
    pipeline_df.to_csv(tmp_csv, index=False)
    interp_file = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
    options_file = run_options(interp_file, TYPE_SELF, max_D=D, out_dir=tmpdir)
    inf_dir = os.path.join(tmpdir, "inf")
    results_file = run_inference(options_file, D=D, out_dir=inf_dir, plot=False, k_min=K_MIN)

    opts = np.load(options_file, allow_pickle=True)
    s_threshold = float(opts["thres_S"])
    res = np.load(results_file, allow_pickle=True)
    S_list = res["S_total_list"].copy()
    R_list = res["R_total_list"].copy()
    var_names = res["var_names"].tolist()
    pairs = res["pairs"].tolist()

    cases_col = var_names.index("cases_sum")
    driver_cols = set(range(len(var_names))) - {cases_col}
    pair_idx = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == driver_cols)

    num_type = 2 ** D
    sk_scores = [float(S_list[pair_idx, s, -1]) for s in range(num_type)]
    r_scores = [float(R_list[pair_idx, s, -1]) for s in range(num_type)]
    return sk_scores, r_scores, s_threshold, D


def run_cluster(args):
    region, country, cluster_id, n_provinces, csv_path = args
    base_df = pd.read_csv(csv_path).drop(columns=["date"])

    # raw = ignoring R (matches sk_lag_analysis.py's convention exactly, but
    # can be vacuous at high D). supported = same search, but restricted to
    # combos with R >= MIN_R - the more trustworthy number at D>2.
    best_sk_raw, best_tlag_raw, best_rlag_raw, best_sign_raw, best_r_raw = -np.inf, None, None, None, None
    best_sk_sup, best_tlag_sup, best_rlag_sup, best_sign_sup, best_r_sup = -np.inf, None, None, None, None
    best_thresh, D = None, None
    all_passing = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for tlag in TEMP_LAGS:
            for rlag in RAIN_LAGS:
                lag_dir = os.path.join(tmpdir, f"t{tlag}_r{rlag}")
                os.makedirs(lag_dir, exist_ok=True)
                try:
                    lagged_df = apply_uniform_lag(base_df, n_provinces, tlag, rlag)
                    sk_scores, r_scores, s_threshold, D = run_one_lag(lagged_df, n_provinces, lag_dir)
                    for s, (sk, r) in enumerate(zip(sk_scores, r_scores)):
                        if sk > best_sk_raw:
                            best_sk_raw, best_tlag_raw, best_rlag_raw = sk, tlag, rlag
                            best_sign_raw, best_r_raw, best_thresh = s, r, s_threshold
                        if r >= MIN_R and sk > best_sk_sup:
                            best_sk_sup, best_tlag_sup, best_rlag_sup = sk, tlag, rlag
                            best_sign_sup, best_r_sup = s, r
                        if sk > SK_THRESHOLD:
                            all_passing.append({"tlag": tlag, "rlag": rlag, "sign_idx": s,
                                                 "sk": sk, "r": r, "threshold": s_threshold})
                except Exception as e:
                    print(f"    lag ({tlag},{rlag}) failed for {region}/{country}/cluster{cluster_id}: {e}")

    all_passing.sort(key=lambda x: x["sk"], reverse=True)
    result = {
        "region": region, "country": country, "label": f"cluster_{cluster_id}",
        "n_provinces": n_provinces, "D": D, "num_sign_combos": (2 ** D if D else None),
        "best_sk_raw": best_sk_raw, "best_r_raw": best_r_raw,
        "best_tlag_raw": best_tlag_raw, "best_rlag_raw": best_rlag_raw, "best_sign_idx_raw": best_sign_raw,
        "best_sk_supported": (best_sk_sup if best_sk_sup > -np.inf else None), "best_r_supported": best_r_sup,
        "best_tlag_supported": best_tlag_sup, "best_rlag_supported": best_rlag_sup,
        "best_sign_idx_supported": best_sign_sup,
        "threshold": best_thresh,
        "passes_raw": bool(best_sk_raw > SK_THRESHOLD),
        "passes_supported": bool(best_sk_sup > SK_THRESHOLD) if best_sk_sup > -np.inf else False,
        "n_passing_combos": len(all_passing),
    }
    print(f"  done  [{region:16s}] {country:20s} cluster_{cluster_id} "
          f"N={n_provinces} D={D}  best_sk_raw={best_sk_raw:.3f} (R={best_r_raw:.4f})  "
          f"best_sk_supported={result['best_sk_supported']}  "
          f"passes_supported={result['passes_supported']}")
    return result, all_passing


def gather_tasks():
    tasks = []
    for region in REGIONS:
        out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
        mv_dir = os.path.join(out_dir, "multivariate")
        man_path = os.path.join(mv_dir, "manifest.csv")
        if not os.path.exists(man_path):
            continue
        man = pd.read_csv(man_path)
        for _, row in man[man["built"]].iterrows():
            tasks.append((region, row["country"], int(row["cluster"]), int(row["n_provinces"]), row["out_path"]))
    return tasks


def main():
    tasks = gather_tasks()
    print(f"{len(tasks)} small clusters to test (multivariate, D<=8)\n")

    n_workers = max(1, os.cpu_count() - 1)
    with mp.Pool(n_workers) as pool:
        outputs = pool.map(run_cluster, tasks)

    results, all_passing_rows = [], []
    for result, passing in outputs:
        results.append(result)
        for p in passing:
            all_passing_rows.append({**{k: result[k] for k in ("region", "country", "label", "n_provinces", "D")}, **p})

    out_df = pd.DataFrame(results)
    out_df.to_csv("figures/gobi_multivariate_results.csv", index=False)
    print(f"\nwrote figures/gobi_multivariate_results.csv ({len(out_df)} rows)")

    passing_df = pd.DataFrame(all_passing_rows)
    passing_df.to_csv("figures/gobi_multivariate_all_passing.csv", index=False)
    print(f"wrote figures/gobi_multivariate_all_passing.csv ({len(passing_df)} rows)")

    if len(out_df):
        print(f"\npasses: {out_df['passes'].sum()}/{len(out_df)}")


if __name__ == "__main__":
    main()
