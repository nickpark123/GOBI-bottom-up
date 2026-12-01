"""
Random-shuffle surrogate significance testing for every PASSING (lag, sign)
combo found by run_gobi_with_clusters.py (elbow-method clustering,
area-weighted rain/temp composites) - the piece that was still missing:
sk_lag_analysis.py / run_gobi_with_clusters.py only compute the raw S(k)
score against a fixed noise-derived threshold, with no significance test.

Reuses the EXACT method already implemented in surrogate_test.py
(_process_candidate) rather than inventing a new one: shuffle ONE driver at
a time (np.random.permutation on that driver's own series only, keeping the
other driver and the case series in their real order), recompute the score
on each shuffled surrogate, and compare the real score against that
bootstrap null with a one-sided z-test (ztest(..., alternative="smaller")) -
same statistical test surrogate_test.py uses, just computed from our
apply_lag/run_one_lag S(k) pipeline (the incremental bottom-up score,
TYPE_SELF=-1) instead of surrogate_test.py's own compute_RDS_general/
compute_score (a different, non-incremental TYPE_SELF=0 statistic) - so the
thing being significance-tested actually matches what "the results" here
are, rather than silently switching to a different score definition.

For each passing combo this gives ONE p-value per driver (temp_p, rain_p) -
both need to be significant for the combo to be treated as a genuine joint
(temp, rain) -> cases regulation, matching the project's existing
delta_test/surrogate_test convention of requiring every driver in a combo to
clear its own bootstrap test.

Usage:
    python run_surrogate_shuffle_test.py

Reads:
    figures/gobi_with_clusters_all_passing.csv (area-weighted results)
Writes:
    figures/gobi_surrogate_results.csv - one row per (unit, combo) tested,
        with temp_p, rain_p, and significant (both < ALPHA) columns
"""
import os
import tempfile
import multiprocessing as mp

import numpy as np
import pandas as pd
from statsmodels.stats.weightstats import ztest

from sk_lag_analysis import apply_lag, run_one_lag, SIGN_LABELS
from run_gobi_with_clusters import gather_tasks

N_SURROGATES = 50
ALPHA = 0.05


def shuffle_one_driver(lagged_df, driver_col, rng):
    surr = lagged_df.copy()
    surr[driver_col] = surr[driver_col].values[rng.permutation(len(surr))]
    return surr


def driver_p_value(lagged_df, driver_col, sign_idx, real_sk, rng, tmp_root, label_for_errors):
    """same test as surrogate_test.py._process_candidate: shuffle only this
    one driver, recompute the score N_SURROGATES times, one-sided z-test of
    whether the bootstrap null's mean is significantly SMALLER than the
    real score (i.e. the real relationship is stronger than chance)."""
    boot_scores = []
    for i in range(N_SURROGATES):
        surr = shuffle_one_driver(lagged_df, driver_col, rng)
        tmp_dir = os.path.join(tmp_root, f"{driver_col}_{i}")
        os.makedirs(tmp_dir, exist_ok=True)
        try:
            sk_scores, _ = run_one_lag(surr, tmp_dir)
            boot_scores.append(sk_scores[sign_idx])
        except Exception as e:
            print(f"    surrogate {driver_col}#{i} failed for {label_for_errors}: {e}")

    bv = np.array(boot_scores)
    bv = bv[~np.isnan(bv)]
    if len(bv) < 5 or np.std(bv) == 0:
        return float("nan"), len(bv), float("nan"), float("nan")
    _, pv = ztest(bv, value=real_sk, alternative="smaller")
    return float(pv), len(bv), float(bv.mean()), float(bv.std())


def test_one_combo(args):
    unit_type, region, country, label, base_df, tlag, rlag, sign, real_sk = args
    sign_idx = SIGN_LABELS.index(sign)
    lagged_df = apply_lag(base_df, tlag, rlag)
    err_label = f"{country}/{label} (t{tlag},r{rlag},{sign})"

    rng = np.random.default_rng(hash((country, label, tlag, rlag, sign)) % (2**32))
    with tempfile.TemporaryDirectory() as tmp_root:
        temp_p, temp_n, temp_mean, temp_std = driver_p_value(
            lagged_df, "y1_TMEAN", sign_idx, real_sk, rng, tmp_root, err_label)
        rain_p, rain_n, rain_mean, rain_std = driver_p_value(
            lagged_df, "y2_RAINFALL", sign_idx, real_sk, rng, tmp_root, err_label)

    both_ok = temp_p == temp_p and rain_p == rain_p  # neither is NaN
    significant = bool(both_ok and temp_p < ALPHA and rain_p < ALPHA)

    result = {
        "unit_type": unit_type, "region": region, "country": country, "label": label,
        "tlag": tlag, "rlag": rlag, "sign": sign, "real_sk": real_sk,
        "temp_p": temp_p, "temp_boot_n": temp_n, "temp_boot_mean": temp_mean, "temp_boot_std": temp_std,
        "rain_p": rain_p, "rain_boot_n": rain_n, "rain_boot_mean": rain_mean, "rain_boot_std": rain_std,
        "significant": significant,
    }
    print(f"  done  [{unit_type:8s}] {err_label}  real_sk={real_sk:.3f}  "
          f"temp_p={temp_p:.3f}  rain_p={rain_p:.3f}  significant={significant}")
    return result


def main():
    passing = pd.read_csv("figures/gobi_with_clusters_all_passing.csv")
    print(f"{len(passing)} passing combos to surrogate-test across "
          f"{passing[['unit_type','country','label']].drop_duplicates().shape[0]} units")

    base_tasks = gather_tasks(weighting="area", include_provinces=True)
    base_df_lookup = {(t[1], t[2], t[3]): t[4] for t in base_tasks}  # (region,country,label) -> df

    tasks = []
    for _, row in passing.iterrows():
        key = (row["region"], row["country"], row["label"])
        base_df = base_df_lookup.get(key)
        if base_df is None:
            print(f"  skip - no base series found for {key}")
            continue
        tasks.append((row["unit_type"], row["region"], row["country"], row["label"],
                       base_df, int(row["tlag"]), int(row["rlag"]), row["sign"], float(row["sk"])))

    print(f"{len(tasks)} (unit, combo) pairs to test, {N_SURROGATES} surrogates x 2 drivers each = "
          f"{len(tasks) * N_SURROGATES * 2} total pipeline runs\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"running with {n_workers} parallel workers...\n")
    with mp.Pool(n_workers) as pool:
        results = pool.map(test_one_combo, tasks)

    out_df = pd.DataFrame(results)
    out_path = "figures/gobi_surrogate_results.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nwrote {out_path}")

    if len(out_df):
        sig = out_df["significant"].sum()
        print(f"significant combos (p < {ALPHA}): {sig}/{len(out_df)} ({sig/len(out_df):.1%})")
        units = out_df.groupby(["unit_type", "country", "label"])["significant"].any()
        print(f"units with >=1 significant combo: {units.sum()}/{len(units)}")
        print(units.groupby("unit_type").agg(["sum", "count"]))


if __name__ == "__main__":
    main()
