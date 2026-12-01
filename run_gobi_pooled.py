"""
Pooled-evidence GOBI for climate clusters: instead of collapsing a cluster's
provinces into ONE area-weighted-average series (run_gobi_with_clusters.py),
keep every province's own real values and let GOBI's pairwise sign-consistency
comparison draw from ALL of them at once - a bigger pile of evidence feeding
the same 2-driver (temp, rain) question, rather than a bigger question.

Contrast with the two other designs tried:
  - run_gobi_with_clusters.py: average the provinces -> ~45 points, ~2k pairs,
    D=2. Strong-signal provinces get diluted by weak-signal cluster-mates.
  - legacy/run_gobi_multivariate.py: each province's rain/temp as its OWN driver
    dimension -> D=2N, 2^2N sign combos. Statistically vacuous past N~3: the
    top-scoring combos had R~1e-5 (essentially no pairs matched, so S
    defaulted to 1.0). Abandoned.
  - THIS: still D=2 and 4 sign combos, but the pair pool is every province's
    points combined -> ~10x the points, ~100x the pairs.

Why this needs its own pairwise loop instead of concatenating provinces into
one CSV and reusing the stock pipeline:
  - DERIVATIVE: general_inference.compute_derivative is np.gradient, a local
    finite difference. Concatenating province A's last month next to province
    B's first month would manufacture a bogus derivative across that seam.
    Here each province's derivative is computed inside its own series, then
    the results are pooled.
  - NORMALIZATION: interpolation_module.run min-max normalizes over the whole
    file. Pooled in one file, a high-case province would set the range and
    squash a low-case province's variation toward zero. Here each province is
    interpolated + normalized on its own (one interpolation_module.run call
    per province), so each contributes comparable-scale variation.
Only after both of those are done per-province does anything get pooled.

The pairwise math mirrors general_inference.compute_RDS_bottomup exactly
(TYPE_SELF=-1: keep pairs with Y_d < 0; score = sign_factor * prod(X_diffs)
* Y_d * f_d; S = (sum_pos + sum_neg) / (|sum_pos| + |sum_neg|)), just
accumulated over the pooled pair set rather than one series' time pairs. The
final S is a sum over all pairs, so it does not depend on pooling order.

--pairs controls which comparisons enter the pile:
    all    (default) every ordered pair in the pool - within-province time
           pairs AND across-province pairs. The "bigger evidence pile" idea.
    within only pairs from the same province (so it is the same comparisons
           the per-province runs make, just tallied into one cluster total -
           a useful control: no new pair types, only pooled bookkeeping)
    across only pairs between different provinces

SCOPE: CLUSTERED provinces only. Reads anomaly_clusters.csv, which contains
only provinces that were actually clustered - pooling is meaningless for a
province with no cluster-mates. The unclustered ("gappy") provinces were
already tested individually by run_gobi_with_clusters.py and are carried into
the map output from its results file, so nothing needs re-running for them.

Usage:
    python run_gobi_pooled.py
    python run_gobi_pooled.py --pairs within
    python run_gobi_pooled.py --max-provinces 15

Writes:
    figures/gobi_pooled_results.csv      - one row per cluster (one answer)
    figures/gobi_pooled_all_passing.csv  - every (lag, sign) clearing threshold
    figures/gobi_pooled_map_data.csv     - ONE ROW PER PROVINCE, map-ready:
        every clustered province carrying its cluster's result, plus the
        individually-tested unclustered provinces, with the same
        status/color/sign/lag columns build_map_data.py produces - so a map
        can be drawn straight from this file with no recomputation.
"""
import argparse
import contextlib
import io
import itertools
import os
import signal
import sys
import tempfile
import time
import multiprocessing as mp

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))

from interpolation_module import run as run_interpolation
from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from build_cluster_composite_series import build_country_window

REGIONS = ["Caribbean", "Central America", "East Asia", "Middle East",
           "North America", "Pacific", "South America", "South Asia", "Southeast Asia"]

TYPE_SELF     = -1
TIME_INTERVAL = 0.1
TEMP_LAGS     = [0, 1, 2, 3]
RAIN_LAGS     = [0, 1, 2, 3]
SIGN_COMBOS   = list(itertools.product([1, -1], repeat=2))  # (temp, rain)
SIGN_LABELS   = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
# compute_RDS_bottomup's sign_factor for TYPE_SELF=-1 is -prod(signs),
# precomputed per sign combo so the inner loop is a lookup, not a np.prod.
SIGN_FACTOR   = np.array([-float(np.prod(s)) for s in SIGN_COMBOS])
SK_THRESHOLD  = 0.85
CHUNK         = 256   # rows of the pair matrix computed at once


# ----------------------------------------------------------------------
# per-province series assembly
# ----------------------------------------------------------------------
def read_cluster_assignments(region, k_method="elbow"):
    """Just the cluster table - a small CSV read, no time-series loading."""
    out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
    if k_method == "gap":
        out_dir += "_gapstat"
    try:
        clusters = pd.read_csv(f"{out_dir}/anomaly_clusters.csv")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return None
    return None if clusters.empty else clusters


def load_region_raw(region):
    """The expensive part: every province's monthly series for the region."""
    raw = get_segment_filtered_raw(load_region_data(region))
    return raw.assign(date=pd.to_datetime(raw["date"]))


def load_region_clusters(region, k_method="elbow"):
    """-> (clusters_df, raw_df) for one region, or (None, None) if no clusters."""
    clusters = read_cluster_assignments(region, k_method)
    if clusters is None:
        return None, None
    return clusters, load_region_raw(region)


def member_series(raw, country, provinces, os_, oe_):
    """{province: monthly DataFrame[y1_TMEAN, y2_RAINFALL, y4_CASES]} over the
    country's shared clustering window, gaps interpolated - the same unit
    conversions and reindex-then-interpolate get_province_df does."""
    full_range = pd.date_range(os_, oe_, freq="MS")
    sub = raw[(raw["country"] == country) & (raw["province"].isin(provinces)) &
              (raw["date"] >= os_) & (raw["date"] <= oe_)]
    out = {}
    for p, g in sub.groupby("province"):
        g = g.drop_duplicates(subset="date").set_index("date").reindex(full_range)
        df = pd.DataFrame({
            "y1_TMEAN":    g["tmean"] - 273.15,
            "y2_RAINFALL": g["total_prec"] * 1000.0,
            "y4_CASES":    g["total_cases"],
        }).interpolate().dropna()
        if len(df) >= 24:
            out[p] = df.reset_index(drop=True)
    return out


def apply_lag(df, tmean_lag, rain_lag):
    df = df.copy()
    if tmean_lag > 0:
        df["y1_TMEAN"] = df["y1_TMEAN"].shift(tmean_lag)
    if rain_lag > 0:
        df["y2_RAINFALL"] = df["y2_RAINFALL"].shift(rain_lag)
    return df.iloc[max(tmean_lag, rain_lag):].reset_index(drop=True)


class _Discard(io.TextIOBase):
    """Swallows writes without buffering them (unlike io.StringIO, which would
    grow all run long)."""

    def write(self, s):
        return len(s)


VERBOSE = False


def interpolate_normalize(df, tmpdir, tag, force_method=None):
    """one interpolation_module.run for ONE province: spline/fourier/etc fit at
    TIME_INTERVAL resolution + min-max normalization computed on this province
    alone. Returns (y_norm [T,3], dt, method).

    interpolation_module.run prints an RMSE table per call - hundreds of times
    per cluster, from every worker at once, which buries the progress lines.
    Suppressed unless --verbose.
    """
    tmp_csv = os.path.join(tmpdir, f"{tag}.csv")
    df.to_csv(tmp_csv, index=False)
    if VERBOSE:
        npz_path = run_interpolation(tmp_csv, TIME_INTERVAL, out_dir=tmpdir,
                                      force_method=force_method)
    else:
        with contextlib.redirect_stdout(_Discard()):
            npz_path = run_interpolation(tmp_csv, TIME_INTERVAL, out_dir=tmpdir,
                                          force_method=force_method)
    d = np.load(npz_path, allow_pickle=True)
    y_norm = d["y_norm"]
    t_fit = d["t_fit"]
    dt = float(t_fit[1] - t_fit[0])
    return y_norm, dt, str(d["method"])


# ----------------------------------------------------------------------
# pooled pairwise S(k)
# ----------------------------------------------------------------------
def pooled_scores(X1, X2, Y, F, prov_id, pair_mode="all"):
    """Mirrors compute_RDS_bottomup's accumulation (TYPE_SELF=-1) over the
    pooled pair set. Returns (S per sign combo, R per sign combo).

    S = (sum_pos + sum_neg) / (|sum_pos| + |sum_neg|) per sign combo, summed
    over every ordered pair (i != j) allowed by pair_mode. Order-independent.
    """
    M = len(Y)
    num_type = len(SIGN_COMBOS)
    sum_pos = np.zeros(num_type)
    sum_neg = np.zeros(num_type)
    count = np.zeros(num_type)
    total_pairs = 0

    # per-province point counts, used to get total_pairs analytically instead
    # of materializing (and .sum()-ing) a chunk x M boolean "allowed" matrix.
    prov_counts = np.bincount(prov_id, minlength=int(prov_id.max()) + 1)

    for start in range(0, M, CHUNK):
        stop = min(start + CHUNK, M)
        sl = slice(start, stop)
        n_rows = stop - start

        # Y_d is the ONLY full chunk x M matrix built. The other three diffs
        # are computed on just the surviving pairs (see below) - TYPE_SELF=-1
        # discards roughly half of them, so materializing x1_d/x2_d/f_d up
        # front would compute and store ~2x more than is ever used.
        Y_d = Y[sl, None] - Y[None, :]

        valid = Y_d < 0                      # TYPE_SELF = -1
        # i == j needs no explicit mask: Y[i] - Y[i] == 0, never < 0.
        if pair_mode == "all":
            total_pairs += n_rows * M - n_rows        # all ordered pairs, minus diagonal
        else:
            same_row = prov_counts[prov_id[sl]]
            if pair_mode == "within":
                total_pairs += int((same_row - 1).sum())
                valid &= prov_id[sl, None] == prov_id[None, :]
            else:                                     # across
                total_pairs += int((M - same_row).sum())
                valid &= prov_id[sl, None] != prov_id[None, :]

        if not valid.any():
            continue

        rows_i, cols_j = np.nonzero(valid)
        gi = rows_i + start                  # chunk-local row -> pooled index
        Y_dv = Y_d[rows_i, cols_j]
        x1_dv = X1[gi] - X1[cols_j]
        x2_dv = X2[gi] - X2[cols_j]
        f_dv = F[gi] - F[cols_j]

        score_base = x1_dv * x2_dv * Y_dv * f_dv

        # SIGN_COMBOS is product([1,-1], repeat=2), so (x1<0)*2 + (x2<0)
        # indexes it directly: 0=(+,+) 1=(+,-) 2=(-,+) 3=(-,-). One bincount
        # pass replaces four full-array boolean masks.
        code = (x1_dv < 0).astype(np.int8) * 2 + (x2_dv < 0)
        scores = SIGN_FACTOR[code] * score_base

        lp = scores > 0
        ln = scores < 0
        sum_pos += np.bincount(code[lp], weights=scores[lp], minlength=num_type)
        sum_neg += np.bincount(code[ln], weights=scores[ln], minlength=num_type)
        count += np.bincount(code[lp | ln], minlength=num_type)

    S = np.ones(num_type)
    R = np.zeros(num_type)
    for i in range(num_type):
        den = abs(sum_pos[i]) + abs(sum_neg[i])
        S[i] = 1.0 if den == 0 else (sum_pos[i] + sum_neg[i]) / den
        R[i] = count[i] / total_pairs if total_pairs else 0.0
    return S, R, total_pairs


# ----------------------------------------------------------------------
# one cluster = one answer
# ----------------------------------------------------------------------
def run_cluster(args):
    region, country, cluster_id, series, pair_mode = args
    provinces = sorted(series.keys())
    n_prov = len(provinces)

    best = {"sk": -np.inf, "tlag": None, "rlag": None, "sign": None, "r": None}
    all_passing = []
    methods = {}
    pool_pts = pool_pairs = 0

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for tlag in TEMP_LAGS:
                for rlag in RAIN_LAGS:
                    X1s, X2s, Ys, Fs, PIDs = [], [], [], [], []
                    for pi, p in enumerate(provinces):
                        lagged = apply_lag(series[p], tlag, rlag)
                        if len(lagged) < 24:
                            continue
                        # method chosen once per province (first lag), reused
                        # after - the 16-method RMSE search is the expensive
                        # part and the series barely changes across lags.
                        # tag is per-province (not per-lag) so each lag
                        # overwrites the previous scratch csv/npz instead of
                        # leaving 16x N files in the temp dir.
                        y_norm, dt, method = interpolate_normalize(
                            lagged, tmpdir, f"p{pi}",
                            force_method=methods.get(p))
                        methods.setdefault(p, method)
                        X1s.append(y_norm[:, 0])
                        X2s.append(y_norm[:, 1])
                        Ys.append(y_norm[:, 2])
                        Fs.append(np.gradient(y_norm[:, 2], dt))  # per-province
                        PIDs.append(np.full(len(y_norm), pi))

                    if len(X1s) < (2 if pair_mode == "across" else 1):
                        continue

                    X1 = np.concatenate(X1s); X2 = np.concatenate(X2s)
                    Y = np.concatenate(Ys);   F = np.concatenate(Fs)
                    PID = np.concatenate(PIDs)

                    S, R, tp = pooled_scores(X1, X2, Y, F, PID, pair_mode)
                    pool_pts, pool_pairs = len(Y), tp

                    for si in range(len(SIGN_COMBOS)):
                        if S[si] > best["sk"]:
                            best = {"sk": float(S[si]), "tlag": tlag, "rlag": rlag,
                                    "sign": SIGN_LABELS[si], "r": float(R[si])}
                        if S[si] > SK_THRESHOLD:
                            all_passing.append({
                                "region": region, "country": country,
                                "label": f"cluster_{cluster_id}", "tlag": tlag,
                                "rlag": rlag, "sign": SIGN_LABELS[si],
                                "sk": float(S[si]), "r": float(R[si]),
                            })
    except Exception as e:
        print(f"  FAILED [{region}] {country} cluster_{cluster_id}: {e}")
        return None, []

    all_passing.sort(key=lambda x: x["sk"], reverse=True)
    result = {
        "region": region, "country": country, "label": f"cluster_{cluster_id}",
        "n_provinces": n_prov, "provinces": ";".join(provinces),
        "pool_points": pool_pts, "pool_pairs": pool_pairs,
        "pair_mode": pair_mode,
        "best_sk": best["sk"], "best_r": best["r"], "best_tlag": best["tlag"],
        "best_rlag": best["rlag"], "best_sign": best["sign"],
        "passes": bool(best["sk"] > SK_THRESHOLD),
        "passing_types": "|".join(sorted({p["sign"] for p in all_passing})),
        "n_passing_combos": len(all_passing),
    }
    return result, all_passing


def gather_tasks(pair_mode, max_provinces, k_method="elbow", done=frozenset()):
    """done: {(region, country, label)} already in the results file - those
    clusters are skipped entirely, including the cost of slicing their member
    series, so a resumed run does no work twice."""
    tasks = []
    for region in REGIONS:
        clusters = read_cluster_assignments(region, k_method)
        if clusters is None:
            continue
        # If every cluster in this region is already done, skip the region's
        # time-series load entirely - that read is the slow part of startup,
        # and a resumed run has no reason to pay it for finished regions.
        if all((region, c, f"cluster_{int(cid)}") in done
               for c, cid in clusters[["country", "cluster"]].drop_duplicates().itertuples(index=False)):
            continue
        raw = load_region_raw(region)
        for country in sorted(clusters["country"].unique()):
            os_, oe_ = build_country_window(raw, country)
            csub = clusters[clusters["country"] == country]
            for cid in sorted(csub["cluster"].unique()):
                if (region, country, f"cluster_{int(cid)}") in done:
                    continue
                provs = csub[csub["cluster"] == cid]["province"].tolist()
                if len(provs) > max_provinces:
                    print(f"  skip {country} cluster_{cid}: {len(provs)} provinces "
                          f"> --max-provinces {max_provinces}")
                    continue
                series = member_series(raw, country, provs, os_, oe_)
                if not series:
                    continue
                tasks.append((region, country, int(cid), series, pair_mode))
    return tasks


# ----------------------------------------------------------------------
# map-ready output
# ----------------------------------------------------------------------
# sign (TMEAN, RAINFALL) -> (rain_effect, temp_effect, color), identical to
# scripts/build_map_data.py's COLOR so the same palette/legend applies.
COLOR = {
    "(+,+)": ("promotes", "promotes", "RED"),
    "(+,-)": ("suppresses", "promotes", "BLUE"),
    "(-,+)": ("promotes", "suppresses", "PURPLE"),
    "(-,-)": ("suppresses", "suppresses", "GREEN"),
}

UNCLUSTERED_RESULTS = "figures/gobi_with_clusters_results.csv"
UNCLUSTERED_PASSING = "figures/gobi_with_clusters_all_passing.csv"


def _map_record(region, country, province, source, unit_label, n_prov,
                 best_sk, best_sign, tlag, rlag, passing_types):
    """One province's map row. status/color follow build_map_data.classify's
    rule: exactly one passing regulation type -> colored; more than one ->
    conflicting/GREY; none -> none/WHITE."""
    # passing_types comes back from a CSV round-trip as NaN (a float) when the
    # unit had no passing combo, so it cannot be treated as a string directly.
    pt = "" if passing_types is None or pd.isna(passing_types) else str(passing_types)
    signs = [s for s in pt.split("|") if s]
    rec = {
        "region": region, "country": country, "province": province,
        "source": source, "unit_label": unit_label, "n_provinces_in_unit": n_prov,
        "best_sk": best_sk, "best_sign": best_sign,
        "tauR": "", "tauT": "", "lag_label": "",
        "passing_types": "|".join(sorted(signs)),
        "status": "none", "color": "WHITE", "rain_effect": "", "temp_effect": "",
    }
    if len(signs) == 1:
        rain_eff, temp_eff, color = COLOR[signs[0]]
        rec.update(status="mapped", color=color, rain_effect=rain_eff,
                   temp_effect=temp_eff, tauR=int(rlag), tauT=int(tlag),
                   lag_label=f"({int(rlag)},{int(tlag)})")
    elif len(signs) > 1:
        rec.update(status="conflicting", color="GREY")
    return rec


def write_map_data(cluster_results, suffix):
    """One row per PROVINCE, ready to render a regulation-type map without
    re-running anything:
      - clustered provinces: inherit their cluster's pooled result (every
        member of a cluster gets the same color - the cluster is the unit that
        was actually tested)
      - unclustered provinces: carried over from run_gobi_with_clusters.py's
        individually-tested rows, so one file covers every tested location

    NOTE: status/color here are threshold-based (S(k) > SK_THRESHOLD) only.
    figures/regulation_maps/province_map.csv applies the stricter
    surrogate-validated rule; these are not interchangeable.
    """
    rows = []

    for r in cluster_results:
        provs = r.get("provinces")
        provs = "" if provs is None or pd.isna(provs) else str(provs)
        for prov in provs.split(";"):
            if not prov:
                continue
            rows.append(_map_record(
                r["region"], r["country"], prov, "cluster_pooled", r["label"],
                r["n_provinces"], r["best_sk"], r["best_sign"],
                r["best_tlag"], r["best_rlag"], r["passing_types"]))

    if os.path.exists(UNCLUSTERED_RESULTS):
        res = pd.read_csv(UNCLUSTERED_RESULTS)
        prov_rows = res[res["unit_type"] == "province"]
        passing_by_unit = {}
        if os.path.exists(UNCLUSTERED_PASSING):
            ap_df = pd.read_csv(UNCLUSTERED_PASSING)
            ap_df = ap_df[ap_df["unit_type"] == "province"]
            for (c, l), g in ap_df.groupby(["country", "label"]):
                passing_by_unit[(c, l)] = "|".join(sorted(g["sign"].unique()))
        for _, r in prov_rows.iterrows():
            rows.append(_map_record(
                r["region"], r["country"], r["label"], "individual", r["label"],
                1, r["best_sk"], r["best_sign"], r["best_tlag"], r["best_rlag"],
                passing_by_unit.get((r["country"], r["label"]), "")))
    else:
        print(f"note: {UNCLUSTERED_RESULTS} not found - map data covers "
              f"clustered provinces only")

    df = pd.DataFrame(rows)
    path = f"figures/gobi_pooled_map_data{suffix}.csv"
    df.to_csv(path, index=False)
    print(f"\nwrote {path} ({len(df)} provinces: "
          f"{(df['source'] == 'cluster_pooled').sum()} clustered, "
          f"{(df['source'] == 'individual').sum()} individual)")
    if len(df):
        print("  " + "  ".join(f"{k}={v}" for k, v in
                                df["status"].value_counts().items()))
    return df


def _init_worker(verbose):
    """Workers ignore Ctrl+C so the SIGINT is handled once, in the parent
    (otherwise the signal races the workers and shutdown is messy). Also
    carries VERBOSE across the process boundary - macOS spawns workers, so
    they re-import this module fresh and would not otherwise see the flag."""
    global VERBOSE
    VERBOSE = verbose
    signal.signal(signal.SIGINT, signal.SIG_IGN)


_STOP = {"flag": False}


def _on_sigint(signum, frame):
    """Flag-based stop instead of relying on KeyboardInterrupt: the parent
    spends most of its time blocked in the imap_unordered iterator, where a
    raised KeyboardInterrupt was observed to be swallowed (the run carried on
    after Ctrl+C). Setting a flag and checking it after each completed cluster
    always works - the cost is that stopping waits for the clusters currently
    in flight. A second Ctrl+C exits immediately."""
    if _STOP["flag"]:
        print("\nsecond Ctrl+C - exiting now (finished clusters are already "
              "saved; rerun to resume, or --map-only to rebuild the map)",
              flush=True)
        os._exit(130)
    _STOP["flag"] = True
    print("\n^C - finishing the clusters already in flight, then saving and "
          "exiting (Ctrl+C again to stop immediately)", flush=True)


def append_rows(path, rows):
    """Append completed work immediately so a killed run keeps everything that
    already finished. Header written only when the file is first created."""
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path),
                               index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", choices=["all", "within", "across"], default="all")
    ap.add_argument("--max-provinces", type=int, default=20,
                     help="skip larger clusters (pair count grows as (N*T)^2)")
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow")
    ap.add_argument("--restart", action="store_true",
                     help="ignore and overwrite existing results; default is to "
                          "resume, skipping clusters already in the results file")
    ap.add_argument("--map-only", action="store_true",
                     help="rebuild the map CSV from existing results and exit - "
                          "for recovering the map after a hard kill (kill -9), "
                          "which skips the normal end-of-run write")
    ap.add_argument("--verbose", action="store_true",
                     help="show interpolation_module's per-call RMSE tables "
                          "(hidden by default - they bury the progress lines)")
    args = ap.parse_args()

    global VERBOSE
    VERBOSE = args.verbose

    suffix = "" if args.pairs == "all" else f"_{args.pairs}"
    results_path = f"figures/gobi_pooled_results{suffix}.csv"
    passing_path = f"figures/gobi_pooled_all_passing{suffix}.csv"

    if args.map_only:
        if not os.path.exists(results_path):
            raise SystemExit(f"no {results_path} to build a map from")
        write_map_data(pd.read_csv(results_path).to_dict("records"), suffix)
        return

    done, prev_results = set(), []
    if args.restart:
        for p in (results_path, passing_path):
            if os.path.exists(p):
                os.remove(p)
    elif os.path.exists(results_path):
        prev = pd.read_csv(results_path)
        prev_results = prev.to_dict("records")
        done = {(r["region"], r["country"], r["label"]) for r in prev_results}
        print(f"resuming: {len(done)} cluster(s) already done in {results_path} "
              f"(use --restart to redo them)")

    print(f"gathering clusters (pairs={args.pairs}, max_provinces={args.max_provinces})...")
    tasks = gather_tasks(args.pairs, args.max_provinces, args.k_method, done)

    total = len(tasks) + len(done)
    completed = len(done)
    print(f"\n{len(tasks)} cluster(s) to run, {total} total\n", flush=True)

    n_workers = max(1, os.cpu_count() - 1)
    interrupted = False
    t0 = time.time()

    if tasks:
        signal.signal(signal.SIGINT, _on_sigint)
        pool = mp.Pool(n_workers, initializer=_init_worker, initargs=(args.verbose,))
        try:
            # imap_unordered streams each result back the moment its worker
            # finishes, so progress is live and every finished cluster is on
            # disk before the next one starts.
            for res, passing in pool.imap_unordered(run_cluster, tasks):
                completed += 1
                if res is not None:
                    prev_results.append(res)
                    append_rows(results_path, [res])
                    append_rows(passing_path, passing)
                    detail = (f"{res['country'][:18]:18s} {res['label']:11s} "
                              f"N={res['n_provinces']:2d} pairs={res['pool_pairs']:>12,d} "
                              f"sk={res['best_sk']:.3f} {res['best_sign']} "
                              f"pass={str(res['passes']):5s}")
                else:
                    detail = "(failed)"
                elapsed = time.time() - t0
                rate = (completed - len(done)) / elapsed if elapsed > 0 else 0
                eta = (total - completed) / rate if rate > 0 else float("nan")
                print(f"[{completed:3d}/{total} {completed / total:6.1%}] {detail} "
                      f"| {elapsed / 60:.1f}m elapsed, ~{eta / 60:.1f}m left",
                      flush=True)
                if _STOP["flag"]:
                    interrupted = True
                    break
            if interrupted:
                pool.terminate()
                print(f"\nstopped at {completed}/{total} ({completed / total:.1%}) "
                      f"- finished clusters are saved in {results_path}; rerun "
                      f"the same command to resume", flush=True)
            else:
                pool.close()
            pool.join()
        except KeyboardInterrupt:
            interrupted = True
            pool.terminate()
            pool.join()
            print(f"\ninterrupted at {completed}/{total} "
                  f"({completed / total:.1%}) - finished clusters are saved in "
                  f"{results_path}; rerun the same command to resume",
                  flush=True)

    print(f"\nwrote {results_path} ({len(prev_results)} rows)")
    print(f"wrote {passing_path}")

    if prev_results:
        n_pass = sum(bool(r["passes"]) for r in prev_results)
        print(f"\npasses: {n_pass}/{len(prev_results)}")
        # map data is rebuilt from everything on disk, so it is complete and
        # usable even after an interrupt.
        write_map_data(prev_results, suffix)

    if interrupted:
        raise SystemExit(130)


if __name__ == "__main__":
    main()
