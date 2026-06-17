"""
S(k) lag analysis for Philippines regional data (zz PHILIPPINES_regions/).

Data is already pipeline-ready (y1_TMEAN in C, y2_RAINFALL in mm, y4_CASES).
No year/month columns — sequential monthly data. y3_RH is dropped for
consistency with the rest of the analysis (TMEAN + RAINFALL -> CASES only).

Output: figures/sk_lag_philippines_regions/PHILIPPINES_REGIONS_sk_lag_table.png
Compare against: figures/sk_lag_summary/PHILIPPINES_sk_lag_table.png (2000-2010)
"""
import os
import glob
import tempfile
import multiprocessing as mp
import numpy as np
import pandas as pd

from sk_lag_analysis import (apply_lag, run_one_lag, make_sk_lag_tables,
                              TEMP_LAGS, RAIN_LAGS, SIGN_LABELS)

SRC_DIR = "Time_series/zz PHILIPPINES_regions"
OUT_DIR = "figures/sk_lag_philippines_regions"

REGION_NAMES = {
    "1":     "Region I (Ilocos)",
    "2":     "Region II (Cagayan Valley)",
    "3":     "Region III (Central Luzon)",
    "4A":    "Region IV-A (CALABARZON)",
    "4B":    "Region IV-B (MIMAROPA)",
    "5":     "Region V (Bicol)",
    "6":     "Region VI (Western Visayas)",
    "7":     "Region VII (Central Visayas)",
    "8":     "Region VIII (Eastern Visayas)",
    "9":     "Region IX (Zamboanga Peninsula)",
    "10":    "Region X (Northern Mindanao)",
    "11":    "Region XI (Davao)",
    "12":    "Region XII (SOCCSKSARGEN)",
    "CAR":   "CAR",
    "CARAGA":"CARAGA (Region XIII)",
    "NCR":   "NCR (Metro Manila)",
}

# Canonical region order (shared with philippines_compare.py for consistent table ordering)
REGION_ORDER = {
    "Region I (Ilocos)":              1,
    "Region II (Cagayan Valley)":     2,
    "Region III (Central Luzon)":     3,
    "Region IV-A (CALABARZON)":       4,
    "Region IV-B (MIMAROPA)":         5,
    "Region V (Bicol)":               6,
    "Region VI (Western Visayas)":    7,
    "Region VII (Central Visayas)":   8,
    "Region VIII (Eastern Visayas)":  9,
    "Region IX (Zamboanga Peninsula)":10,
    "Region X (Northern Mindanao)":   11,
    "Region XI (Davao)":              12,
    "Region XII (SOCCSKSARGEN)":      13,
    "CAR":                            14,
    "CARAGA (Region XIII)":           15,
    "NCR (Metro Manila)":             16,
    # Old-style names for re-generating the original Philippines table
    "ILOCOS (REGION I)":                          1,
    "CAGAYAN VALLEY (REGION II)":                 2,
    "CENTRAL LUZON (REGION III)":                 3,
    "CALABARZON (REGION IV-A)":                   4,
    "MIMAROPA (REGION IV-B)":                     5,
    "BICOL (REGION V)":                           6,
    "WESTERN VISAYAS (REGION VI)":                7,
    "CENTRAL VISAYAS (REGION VII)":               8,
    "EASTERN VISAYAS (REGION VIII)":              9,
    "ZAMBOANGA PENINSULA (REGION IX)":            10,
    "NORTHERN MINDANAO (REGION X)":               11,
    "DAVAO (REGION XI)":                          12,
    "SOCCSKSARGEN (REGION XII)":                  13,
    "CORDILLERA ADMINISTRATIVE REGION (CAR)":     14,
    "CARAGA (REGION XIII)":                       15,
    "AUTONOMOUS REGION IN MUSLIM MINDANAO (ARMM)":16,
}

REGION_SORT_KEY = lambda r: REGION_ORDER.get(r["province"], 99)


def run_region(args):
    path, region_name = args
    df = pd.read_csv(path)[["y1_TMEAN", "y2_RAINFALL", "y4_CASES"]]

    best_sk     = -np.inf
    best_tlag   = None
    best_rlag   = None
    best_sign   = None
    best_thresh = None
    all_passing = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for tlag in TEMP_LAGS:
            for rlag in RAIN_LAGS:
                lag_dir = os.path.join(tmpdir, f"t{tlag}_r{rlag}")
                os.makedirs(lag_dir, exist_ok=True)
                try:
                    lagged_df              = apply_lag(df, tlag, rlag)
                    sk_scores, s_threshold = run_one_lag(lagged_df, lag_dir)
                    for s, sk in enumerate(sk_scores):
                        if sk > best_sk:
                            best_sk     = sk
                            best_tlag   = tlag
                            best_rlag   = rlag
                            best_sign   = SIGN_LABELS[s]
                            best_thresh = s_threshold
                        if s_threshold is not None and sk > s_threshold:
                            all_passing.append({
                                "sk": sk, "tlag": tlag, "rlag": rlag,
                                "sign": SIGN_LABELS[s], "threshold": s_threshold,
                            })
                except Exception as e:
                    print(f"  lag ({tlag},{rlag}) failed for {region_name}: {e}")

    all_passing.sort(key=lambda x: x["sk"], reverse=True)
    return {
        "country":     "PHILIPPINES_REGIONS",
        "region":      "Southeast Asia",
        "province":    region_name,
        "best_sk":     best_sk,
        "best_tlag":   best_tlag,
        "best_rlag":   best_rlag,
        "best_sign":   best_sign,
        "s_threshold": best_thresh,
        "all_passing": all_passing,
    }


def run_region_safe(args):
    path, region_name = args
    try:
        r = run_region(args)
        passing = len(r["all_passing"])
        print(f"  done  {region_name:<35}  sk={r['best_sk']:.3f}  "
              f"lag=({r['best_tlag']},{r['best_rlag']})  "
              f"sign={r['best_sign']}  passing_combos={passing}")
        return r
    except Exception as e:
        print(f"  fail  {region_name}: {e}")
        return None


def main():
    tasks = []
    for path in sorted(glob.glob(f"{SRC_DIR}/timeseries_region_*.csv")):
        stem        = os.path.basename(path).replace("timeseries_region_", "").replace(".csv", "")
        region_name = REGION_NAMES.get(stem, f"Region {stem}")
        tasks.append((path, region_name))

    print(f"Running {len(tasks)} Philippine regions, {len(TEMP_LAGS)*len(RAIN_LAGS)} lag combos each\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"Running with {n_workers} parallel workers...\n")

    with mp.Pool(n_workers) as pool:
        all_results = pool.map(run_region_safe, tasks)

    results = [r for r in all_results if r is not None]
    print(f"\n{len(results)}/{len(tasks)} regions succeeded")

    if results:
        passing = sum(1 for r in results
                      if r["s_threshold"] is not None
                      and r["best_sk"] > r["s_threshold"])
        print(f"Regions passing S(k) threshold: {passing}/{len(results)} ({passing/len(results):.1%})")

        print(f"\nGenerating table -> {OUT_DIR}/")
        make_sk_lag_tables(results, out_dir=OUT_DIR, sort_key=REGION_SORT_KEY)

    print("Done.")


if __name__ == "__main__":
    main()
