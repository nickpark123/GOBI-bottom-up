"""
Random permutation surrogate significance testing for all provinces/sign/lag
combinations that passed the SK_THRESHOLD in sk_lag_analysis.py.

Reads:  figures/sk_lag_all_passing.csv
Writes: figures/surrogate_results/<region>/<country>.csv  (appends each run)

Filter flags (can be combined):
  --region    "Southeast Asia"      run only that region
  --country   THAILAND              run only that country
  --province  BANGKOK               run only that province
  --rows      0:50                  run row slice from sk_lag_all_passing.csv

Results are APPENDED to the output CSV so partial runs accumulate safely.
Already-completed (country, province, sign, tlag, rlag) combos are skipped.

Usage examples:
  python surrogate_all_passing.py --region "Southeast Asia"
  python surrogate_all_passing.py --country THAILAND
  python surrogate_all_passing.py --rows 0:100
  SURROGATE_N=500 python surrogate_all_passing.py --country BRAZIL
"""
import os
import csv
import glob
import argparse
import multiprocessing as mp

import numpy as np

from all_countries import get_province_df
from sk_lag_analysis import apply_lag, SK_THRESHOLD
from surrogate_test2 import run_pipeline

TS_ROOT  = "Time_series"
N_SURR        = int(os.environ.get("SURROGATE_N", "100"))
N_WORKERS     = max(1, os.cpu_count() - 1)
FORCE_METHOD  = "spline"   # spline always wins — skip 16-method search

ALL_PASSING_CSV = "figures/sk_lag_all_passing.csv"
OUT_DIR         = "figures/surrogate_results"

SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
FIELDNAMES  = ["country", "province", "sign", "tlag", "rlag",
               "best_sk", "s_threshold_stored", "thres_S_pipeline",
               "real_pct",
               "null_rain_mean", "null_rain_std", "null_rain_n_exceed",
               "null_tmean_mean", "null_tmean_std", "null_tmean_n_exceed",
               "n_surr", "p_rain", "p_tmean", "significant_rain", "significant_tmean",
               "p_both", "significant_both"]


def country_csv(region, country):
    folder = os.path.join(OUT_DIR, region.replace(" ", "_"))
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{country}.csv")


def find_csv(country):
    matches = glob.glob(f"{TS_ROOT}/*/*{country}*/data.csv")
    matches = [m for m in matches if "(excluded)" not in m and "zz " not in m]
    if not matches:
        raise FileNotFoundError(f"No data.csv found for country: {country}")
    return matches[0]


def pair_index(var_names, pairs):
    cc  = var_names.index("y4_CASES")
    drv = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def _run_real(task):
    """Runs in pool worker (silent=True, n_jobs=1) alongside other real tasks."""
    country, province, region, sign, tlag, rlag, best_sk, s_thr, forced_method = task
    try:
        csv_path      = find_csv(country)
        base_df, _, _ = get_province_df(csv_path, province)
        delayed_df    = apply_lag(base_df, tlag, rlag)
        S_real, thres_S, var_names, pairs, _, best_method = run_pipeline(
            delayed_df, force_method=forced_method, silent=True)
        sign_idx = SIGN_LABELS.index(sign)
        pi       = pair_index(var_names, pairs)
        real_pct = float(np.mean(S_real[pi, sign_idx, :] > SK_THRESHOLD))
        key = (country, province, sign, tlag, rlag)
        return key, delayed_df, pi, sign_idx, real_pct, thres_S, best_method, region, best_sk, s_thr
    except Exception as e:
        print(f"  fail (real)  {country}/{province}  {sign}: {e}", flush=True)
        return None


def _run_surrogate(args):
    """
    Run a single surrogate pipeline. delayed_df passed directly (no _DF_STORE).
    surr_type: "rain" | "tmean" | "both"
    """
    key, surr_type, best_method, pi, sign_idx, delayed_df = args
    surr = delayed_df.copy()
    if surr_type == "rain":
        surr["y2_RAINFALL"] = np.random.permutation(surr["y2_RAINFALL"].values)
    elif surr_type == "tmean":
        surr["y1_TMEAN"] = np.random.permutation(surr["y1_TMEAN"].values)
    else:
        surr["y2_RAINFALL"] = np.random.permutation(surr["y2_RAINFALL"].values)
        surr["y1_TMEAN"]    = np.random.permutation(surr["y1_TMEAN"].values)
    S, _, _, _, _, _ = run_pipeline(surr, force_method=best_method, silent=True)
    return key, surr_type, float(np.mean(S[pi, sign_idx, :] > SK_THRESHOLD))


def load_done():
    """Returns (done_full, done_partial).
    done_full:    combos with p_both already filled — skip entirely.
    done_partial: combos with p_rain/p_tmean done but p_both missing — only run "both".
                  maps combo_key -> {real_pct, region, best_sk, s_threshold_stored, ...}
    """
    done_full    = set()
    done_partial = {}
    for dirpath, _, filenames in os.walk(OUT_DIR):
        for fname in filenames:
            if not fname.endswith(".csv"):
                continue
            with open(os.path.join(dirpath, fname)) as f:
                for row in csv.DictReader(f):
                    key = (row["country"], row["province"], row["sign"],
                           row["tlag"], row["rlag"])
                    if row.get("p_both", "").strip():
                        done_full.add(key)
                    else:
                        done_partial[key] = row
    return done_full, done_partial


def append_results(results):
    by_country = {}
    for r in results:
        key = (r["_region"], r["country"])
        by_country.setdefault(key, []).append(r)

    for (region, country), rows in by_country.items():
        path      = country_csv(region, country)
        write_hdr = not os.path.exists(path)
        clean     = [{k: v for k, v in r.items() if k != "_region"} for r in rows]
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDNAMES)
            if write_hdr:
                w.writeheader()
            w.writerows(clean)


def update_both(key, p_both, significant_both, region, country):
    """Patch p_both and significant_both into an existing CSV row in-place."""
    path = country_csv(region, country)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    combo_key = (key[0], key[1], key[2], str(key[3]), str(key[4]))
    for row in rows:
        rk = (row["country"], row["province"], row["sign"], row["tlag"], row["rlag"])
        if rk == combo_key:
            row["p_both"]           = p_both
            row["significant_both"] = significant_both
            break
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        w.writeheader()
        # ensure all rows have the new fields (fill empty for rows not yet updated)
        for row in rows:
            for fn in FIELDNAMES:
                row.setdefault(fn, "")
            w.writerow({k: row[k] for k in FIELDNAMES})


def _finalize_combo(key, meta):
    """Compute p-values and build result dict once all surrogates for a combo are in."""
    country, province, sign, tlag, rlag = key
    null_rain  = np.array(meta["null_rain"])
    null_tmean = np.array(meta["null_tmean"])
    null_both  = np.array(meta["null_both"])
    real_pct   = meta["real_pct"]

    n_exceed_rain  = int(np.sum(null_rain  >= real_pct))
    n_exceed_tmean = int(np.sum(null_tmean >= real_pct))
    n_exceed_both  = int(np.sum(null_both  >= real_pct))
    p_rain  = float(n_exceed_rain  / N_SURR)
    p_tmean = float(n_exceed_tmean / N_SURR)
    p_both  = float(n_exceed_both  / N_SURR)

    print(f"  done  {country}/{province}  {sign}  tlag={tlag} rlag={rlag}"
          f"  sk={meta['best_sk']:.4f}  real_pct={real_pct:.3f}"
          f"  p_rain={p_rain:.3f}  p_tmean={p_tmean:.3f}  p_both={p_both:.3f}"
          f"  sig_rain={p_rain < 0.05}  sig_tmean={p_tmean < 0.05}  sig_both={p_both < 0.05}",
          flush=True)

    return {
        "_region":             meta["region"],
        "country":             country,
        "province":            province,
        "sign":                sign,
        "tlag":                tlag,
        "rlag":                rlag,
        "best_sk":             meta["best_sk"],
        "s_threshold_stored":  meta["s_threshold_stored"],
        "thres_S_pipeline":    meta["thres_S"],
        "real_pct":            real_pct,
        "null_rain_mean":      float(null_rain.mean()),
        "null_rain_std":       float(null_rain.std()),
        "null_rain_n_exceed":  n_exceed_rain,
        "null_tmean_mean":     float(null_tmean.mean()),
        "null_tmean_std":      float(null_tmean.std()),
        "null_tmean_n_exceed": n_exceed_tmean,
        "n_surr":              N_SURR,
        "p_rain":              p_rain,
        "p_tmean":             p_tmean,
        "significant_rain":    p_rain  < 0.05,
        "significant_tmean":   p_tmean < 0.05,
        "p_both":              p_both,
        "significant_both":    p_both  < 0.05,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region",        default=None)
    p.add_argument("--country",       default=None)
    p.add_argument("--province",      default=None)
    p.add_argument("--rows",          default=None, help="e.g. 0:100")
    p.add_argument("--force-method",  default=None,
                   help="Skip 16-method RMSE search and use this method for all runs "
                        "(e.g. spline, fourier_3). Speeds up Phase 1 significantly.")
    return p.parse_args()


def main():
    args = parse_args()

    with open(ALL_PASSING_CSV) as f:
        all_rows = list(csv.DictReader(f))

    if args.rows:
        start, end = (int(x) if x else None for x in args.rows.split(":"))
        all_rows = all_rows[start:end]
    if args.region:
        all_rows = [r for r in all_rows if r["region"]   == args.region]
    if args.country:
        all_rows = [r for r in all_rows if r["country"]  == args.country]
    if args.province:
        all_rows = [r for r in all_rows if r["province"] == args.province]

    done_full, done_partial = load_done()

    new_rows     = [r for r in all_rows
                    if (r["country"], r["province"], r["sign"], r["tlag"], r["rlag"])
                    not in done_full and
                    (r["country"], r["province"], r["sign"], r["tlag"], r["rlag"])
                    not in done_partial]
    partial_rows = [r for r in all_rows
                    if (r["country"], r["province"], r["sign"], r["tlag"], r["rlag"])
                    in done_partial]

    print(f"Total matching combos : {len(all_rows)}")
    print(f"Fully completed       : {len(done_full)}")
    print(f"Partial (need 'both') : {len(partial_rows)}")
    print(f"New (need all)        : {len(new_rows)}")
    print(f"N_SURR={N_SURR}  workers={N_WORKERS}\n")

    if not new_rows and not partial_rows:
        print("Nothing to do.")
        return

    forced_method = args.force_method or FORCE_METHOD
    print(f"force-method={forced_method}  (skipping 16-method RMSE search)\n")

    # Mark which keys are partial so we know which surr_types to run
    partial_keys = {(r["country"], r["province"], r["sign"], int(r["tlag"]), int(r["rlag"]))
                    for r in partial_rows}

    all_real_tasks = [
        (r["country"], r["province"], r["region"], r["sign"],
         int(r["tlag"]), int(r["rlag"]), float(r["sk"]), float(r["s_threshold"]),
         forced_method)
        for r in new_rows + partial_rows
    ]

    combo_meta      = {}
    surrogate_tasks = []
    

    with mp.get_context("fork").Pool(N_WORKERS) as pool:

        # ── Pass 1: real pipelines in parallel (n_jobs=1 each via silent=True) ──
        n_real = len(all_real_tasks) 
        print(f"Phase 1: {n_real} real pipelines on {N_WORKERS} workers...")
        for result in pool.imap_unordered(_run_real, all_real_tasks):
            if result is None:
                continue
            key, delayed_df, pi, sign_idx, real_pct, thres_S, best_method, region, best_sk, s_thr = result
            country, province, sign, tlag, rlag = key
            is_partial = key in partial_keys

            if is_partial:
                str_key  = (country, province, sign, str(tlag), str(rlag))
                real_pct = float(done_partial[str_key]["real_pct"])

            combo_meta[key] = {
                "region": region, "best_sk": best_sk,
                "s_threshold_stored": s_thr, "thres_S": thres_S,
                "real_pct": real_pct, "pi": pi, "sign_idx": sign_idx,
                "best_method": best_method,
                "null_rain": [], "null_tmean": [], "null_both": [],
                "is_partial": is_partial, "written": False,
            }
            surr_types = ["both"] if is_partial else ["rain", "tmean", "both"]
            for surr_type in surr_types:
                for _ in range(N_SURR):
                    surrogate_tasks.append((key, surr_type, best_method, pi, sign_idx, delayed_df))
            print(f"  real done: {country}/{province}  {sign}  real_pct={real_pct:.3f}", flush=True)

        if not combo_meta:
            print("All pipelines failed.")
            return

        # ── Pass 2: surrogate pipelines in parallel (same pool) ──
        n_surr_total = len(surrogate_tasks)
        print(f"\nPhase 2: {n_surr_total} surrogate pipelines on {N_WORKERS} workers...\n")

        results    = []
        n_done_sur = 0

        for key, surr_type, val in pool.imap_unordered(_run_surrogate, surrogate_tasks):
            meta = combo_meta[key]
            if surr_type == "rain":
                meta["null_rain"].append(val)
            elif surr_type == "tmean":
                meta["null_tmean"].append(val)
            else:
                meta["null_both"].append(val)

            n_done_sur += 1
            if n_done_sur % max(1, n_surr_total // 10) == 0 or n_done_sur == n_surr_total:
                pct = 100 * n_done_sur // n_surr_total
                n_combos_done = sum(1 for m in combo_meta.values() if m["written"])
                print(f"  {pct}%  ({n_done_sur}/{n_surr_total} surrogates, "
                      f"{n_combos_done}/{len(combo_meta)} combos done)", flush=True)

            is_partial = meta["is_partial"]
            rain_done  = is_partial or len(meta["null_rain"])  == N_SURR
            tmean_done = is_partial or len(meta["null_tmean"]) == N_SURR
            both_done  = len(meta["null_both"]) == N_SURR

            if not meta["written"] and rain_done and tmean_done and both_done:
                meta["written"] = True
                country, province, sign, tlag, rlag = key

                if is_partial:
                    str_key   = (country, province, sign, str(tlag), str(rlag))
                    existing  = done_partial[str_key]
                    null_both = np.array(meta["null_both"])
                    p_both    = float(np.sum(null_both >= meta["real_pct"]) / N_SURR)
                    sig_both  = p_both < 0.05
                    update_both(key, p_both, sig_both, meta["region"], country)
                    print(f"  both done: {country}/{province}  {sign}  "
                          f"p_both={p_both:.3f}  sig_both={sig_both}", flush=True)
                    results.append({"significant_rain":  existing.get("significant_rain"),
                                    "significant_tmean": existing.get("significant_tmean"),
                                    "significant_both":  sig_both})
                else:
                    r = _finalize_combo(key, meta)
                    results.append(r)
                    append_results([r])

    sig = sum(1 for r in results
              if r.get("significant_rain") or r.get("significant_tmean") or r.get("significant_both"))
    print(f"\n{len(results)}/{len(new_rows) + len(partial_rows)} combos completed")
    print(f"Significant (any p < 0.05): {sig}/{len(results)}")
    print(f"Results saved -> {OUT_DIR}/<region>/<country>.csv")


if __name__ == "__main__":
    main()

