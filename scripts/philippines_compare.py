"""
Compare S(k) lag results between:
  OLD: figures/sk_lag_results.csv  (PHILIPPINES provinces, 2000-2010)
  NEW: zz PHILIPPINES_regions/     (regional data, newer period)

Prints a terminal comparison by region.
"""
import os
import glob
import tempfile
import multiprocessing as mp
import numpy as np
import pandas as pd

from sk_lag_analysis import (apply_lag, run_one_lag,
                              TEMP_LAGS, RAIN_LAGS, SIGN_LABELS)
from philippines_regions_sk_lag import run_region_safe, REGION_NAMES, SRC_DIR

# Map old province names -> short region key for matching
OLD_NAME_MAP = {
    "ILOCOS (REGION I)":                          "1",
    "CAGAYAN VALLEY (REGION II)":                 "2",
    "CENTRAL LUZON (REGION III)":                 "3",
    "CALABARZON (REGION IV-A)":                   "4A",
    "MIMAROPA (REGION IV-B)":                     "4B",
    "BICOL (REGION V)":                           "5",
    "WESTERN VISAYAS (REGION VI)":                "6",
    "CENTRAL VISAYAS (REGION VII)":               "7",
    "EASTERN VISAYAS (REGION VIII)":              "8",
    "ZAMBOANGA PENINSULA (REGION IX)":            "9",
    "NORTHERN MINDANAO (REGION X)":               "10",
    "DAVAO (REGION XI)":                          "11",
    "SOCCSKSARGEN (REGION XII)":                  "12",
    "CORDILLERA ADMINISTRATIVE REGION (CAR)":     "CAR",
    "CARAGA (REGION XIII)":                       "CARAGA",
    "AUTONOMOUS REGION IN MUSLIM MINDANAO (ARMM)":"ARMM",
}


def run_new_data():
    tasks = []
    for path in sorted(glob.glob(f"{SRC_DIR}/timeseries_region_*.csv")):
        stem        = os.path.basename(path).replace("timeseries_region_", "").replace(".csv", "")
        region_name = REGION_NAMES.get(stem, f"Region {stem}")
        tasks.append((path, region_name))

    n_workers = max(1, os.cpu_count() - 1)
    with mp.Pool(n_workers) as pool:
        results = pool.map(run_region_safe, tasks)

    return {REGION_NAMES.get(
                os.path.basename(glob.glob(f"{SRC_DIR}/timeseries_region_*.csv")[i])
                .replace("timeseries_region_","").replace(".csv",""),
                ""): r
            for i, r in enumerate(results) if r is not None}


def main():
    # Load old results
    old_df = pd.read_csv("figures/sk_lag_results.csv")
    old_ph = old_df[old_df["country"] == "PHILIPPINES"].copy()

    old = {}
    for _, row in old_ph.iterrows():
        key = OLD_NAME_MAP.get(row["province"])
        if key:
            old[key] = row

    # Run new data
    print("Running new regional data...\n")
    tasks = []
    for path in sorted(glob.glob(f"{SRC_DIR}/timeseries_region_*.csv")):
        stem        = os.path.basename(path).replace("timeseries_region_", "").replace(".csv", "")
        region_name = REGION_NAMES.get(stem, f"Region {stem}")
        tasks.append((path, region_name))

    n_workers = max(1, os.cpu_count() - 1)
    with mp.Pool(n_workers) as pool:
        raw_results = pool.map(run_region_safe, tasks)

    new = {}
    for r in raw_results:
        if r is None:
            continue
        stem = next((k for k, v in REGION_NAMES.items() if v == r["province"]), None)
        if stem:
            new[stem] = r

    # Print comparison
    sep = "=" * 90
    print(f"\n{sep}")
    print("PHILIPPINES REGIONAL S(k) COMPARISON")
    print(f"{'Region':<35} {'OLD best sign':>14} {'OLD pass':>9} {'NEW best sign':>14} {'NEW pass':>9} {'Match':>6}")
    print("-" * 90)

    all_keys = sorted(set(list(old.keys()) + list(new.keys())))
    same_sign = same_pass = total_shared = 0

    for key in all_keys:
        o = old.get(key)
        n = new.get(key)
        name = REGION_NAMES.get(key, key)

        if o is not None and n is not None:
            total_shared += 1
            o_sign  = o["best_sign"]
            o_pass  = "PASS" if o["passes"] else "fail"
            n_sign  = n["best_sign"]
            n_pass  = "PASS" if (n["s_threshold"] is not None and n["best_sk"] > n["s_threshold"]) else "fail"
            sign_match = "✓" if o_sign == n_sign else "✗"
            pass_match = "✓" if o_pass == n_pass else "✗"
            if o_sign == n_sign:
                same_sign += 1
            if o_pass == n_pass:
                same_pass += 1
            print(f"  {name:<33} {o_sign:>14} {o_pass:>9} {n_sign:>14} {n_pass:>9}   {sign_match}{pass_match}")
        elif o is not None:
            o_sign = o["best_sign"]
            o_pass = "PASS" if o["passes"] else "fail"
            print(f"  {name:<33} {o_sign:>14} {o_pass:>9} {'(no new data)':>14} {'':>9}")
        else:
            n_sign = n["best_sign"]
            n_pass = "PASS" if (n["s_threshold"] is not None and n["best_sk"] > n["s_threshold"]) else "fail"
            print(f"  {name:<33} {'(no old data)':>14} {'':>9} {n_sign:>14} {n_pass:>9}")

    print("-" * 90)
    print(f"\nOf {total_shared} matched regions:")
    print(f"  Same best sign:        {same_sign}/{total_shared}")
    print(f"  Same pass/fail result: {same_pass}/{total_shared}")

    # Sign breakdown
    print("\n--- Sign distribution ---")
    old_signs = [old[k]["best_sign"] for k in all_keys if k in old]
    new_signs = [new[k]["best_sign"] for k in all_keys if k in new]
    all_signs = sorted(set(old_signs + new_signs))
    print(f"  {'Sign':<10} {'Old count':>10} {'New count':>10}")
    for sign in all_signs:
        print(f"  {sign:<10} {old_signs.count(sign):>10} {new_signs.count(sign):>10}")

    print(f"\n{sep}")
    print("Done.")


if __name__ == "__main__":
    main()
