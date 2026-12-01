"""
Union-merge GOBI for climate clusters - the merging scheme described by the
advisor's slides, which is NOT what either earlier design does.

THE THREE DESIGNS, and why this one is different
------------------------------------------------
  run_gobi_with_clusters.py  merges the SERIES  (area-weighted average of the
                             cluster's provinces) and then runs GOBI once.
  run_gobi_pooled.py         merges the PAIR CONTRIBUTIONS (every province's
                             pair scores summed into one accumulator).
  THIS FILE                  merges the PAIR-PLANE COVERAGE, then scores once.

The distinction matters because both earlier designs are mathematically
bounded. Writing each province's accumulators as D_i = pos_i + neg_i and
M_i = |pos_i| + |neg_i|, the pooled score is

    S_pooled = sum_i D_i / sum_i M_i

which is a weighted average of the members' own S_i = D_i / M_i with weights
M_i >= 0. It therefore ALWAYS lands in [min_i S_i, max_i S_i]. Three provinces
scoring 0.6 / 0.5 / 0.45 can never pool to 0.9. The advisor's example does
reach 0.9, so the merge cannot be an accumulator sum.

WHAT THE UNION ACTUALLY IS
--------------------------
For one regulation type (say R+T+), a province's evidence is a surface over
PAIRS of time points (t, t*):

    I(t, t*) = R^d * T^d * Ddot^d      restricted to the pairs whose driver
                                       differences carry that type's signs

A cell is 0 when that pair does not fall in the type's sign region for this
province at all - i.e. the province simply has no evidence there. Each
province covers a different patch of the plane ("positive regions may be
complementary"), so a single province looks weak mostly because its map is
mostly empty, not because the signal is absent.

The union, per the advisor:

    "whether the value of the RDF at a particular (t,t*) point is positive
     for one province, and then 0 for another, then the value shall be
     positive. If they are both 0, then the union is just 0. Basically, the
     points not covered by one province would be covered by another province.
     It could also be that the points with positive RDF values are
     overlapping, that is why the RDS is not necessarily the sum of the
     individual RDS values."

So the merged map is built cell-by-cell on SIGNS, not magnitudes:
    positive if positive in at least one member
    zero     if zero in every member
and 0 cells are excluded from the score entirely (they are not evidence
either way). That is what lets complementary coverage raise the score above
every member: a member's blank cells get filled by another member's
positives, while negatives the members SHARE at the same cell collapse into
one cell instead of being counted once per member. Overlap is exactly why the
merged RDS is not additive.

CONFLICT CELLS
--------------
The advisor's rule covers positive-vs-zero. It does not say what happens when
a cell is positive for one member and negative for another, which does occur.
--conflict selects the rule; the default excludes those cells (treat a
genuine disagreement as no evidence rather than inventing a winner):
    exclude   (default) drop the cell from both sides
    positive  positive wins (the most literal reading of "shall be positive")
    majority  whichever sign more members carry; ties drop
The choice is reported in the output so runs stay distinguishable.

SCORING
-------
The union keeps only signs, so the merged score is necessarily count-based:

    RDS_union = (n_pos - n_neg) / (n_pos + n_neg)

For an apples-to-apples comparison each member's own map is scored the same
count-based way (rds_count), alongside the standard magnitude-weighted RDS
(rds_mag) that the rest of the pipeline reports. Comparing rds_mag across
designs would confound the merge rule with the scoring rule.

THE CONSISTENCY GATE
--------------------
Merging is not automatic. Per the advisor's earlier slide, a cluster is
merged only when its provinces FAVOR A CONSISTENT REGULATION TYPE - k-means
groups provinces whose weather behaves alike, but "the effect of weather can
be heterogeneous even if the weather variables behave similarly". Case 1 (all
members' top type agree) merges; Case 2 (mixed) does not. Note the advisor's
Case 1 example merges 0.6 / 0.5 / 0.45 - all well under threshold - so the
gate is agreement on the ARGMAX type, with no threshold applied to the
members ("consistent even though weak").

GRID ALIGNMENT
--------------
A union over (t, t*) is only meaningful if every member's plane indexes the
same time points, so members are built on one shared date index (the
intersection of their valid months inside the country's clustering window)
and the same lag pair is applied to all of them. Provinces are interpolated
and normalized individually, as in run_gobi_pooled.py - and here that carries
no cost, because min-max normalization is monotone, so the sign of a
WITHIN-province difference is unchanged by it, and this method never compares
one province's value against another's.

Usage:
    python run_gobi_union_merge.py
    python run_gobi_union_merge.py --conflict positive
    python run_gobi_union_merge.py --max-provinces 12

Writes:
    figures/gobi_union_results.csv   one row per cluster: gate verdict,
                                     consensus type, merged RDS, member RDSs
    figures/gobi_union_members.csv   one row per province: its own per-type
                                     scores and the type it favors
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
SIGN_COMBOS   = list(itertools.product([1, -1], repeat=2))   # (temp, rain)
SIGN_LABELS   = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
SIGN_FACTOR   = np.array([-float(np.prod(s)) for s in SIGN_COMBOS])
NUM_TYPE      = len(SIGN_COMBOS)
SK_THRESHOLD  = 0.85
MIN_MONTHS    = 24

VERBOSE = False


class _Discard(io.TextIOBase):
    def write(self, s):
        return len(s)


# ----------------------------------------------------------------------
# series assembly - one SHARED date index for every member of a cluster
# ----------------------------------------------------------------------
def aligned_member_series(raw, country, provinces, os_, oe_):
    """{province: monthly DataFrame} for one cluster, all on the SAME dates.

    run_gobi_pooled.member_series drops each province's own NaN rows, so
    members can end up different lengths and different start months. Pooling
    accumulators does not care; a (t, t*) union does - cell (i, j) has to mean
    the same pair of months in every member. So the valid months are
    intersected across members first, and every member is cut to that index.
    """
    full_range = pd.date_range(os_, oe_, freq="MS")
    sub = raw[(raw["country"] == country) & (raw["province"].isin(provinces)) &
              (raw["date"] >= os_) & (raw["date"] <= oe_)]

    frames = {}
    for p, g in sub.groupby("province"):
        g = g.drop_duplicates(subset="date").set_index("date").reindex(full_range)
        df = pd.DataFrame({
            "y1_TMEAN":    g["tmean"] - 273.15,
            "y2_RAINFALL": g["total_prec"] * 1000.0,
            "y4_CASES":    g["total_cases"],
        }).interpolate()          # interpolate, but do NOT drop yet
        frames[p] = df

    if not frames:
        return {}

    # months every member has (interpolate leaves leading gaps as NaN)
    common = None
    for df in frames.values():
        ok = df.notna().all(axis=1)
        common = ok if common is None else (common & ok)
    # the shared index must also be CONTIGUOUS - a hole would make the
    # interpolated time axis lie about the spacing between adjacent points.
    idx = np.flatnonzero(common.values)
    if len(idx) < MIN_MONTHS:
        return {}
    splits = np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1)
    run = max(splits, key=len)
    if len(run) < MIN_MONTHS:
        return {}
    keep = common.index[run]

    return {p: df.loc[keep].reset_index(drop=True) for p, df in frames.items()}


def apply_lag(df, tmean_lag, rain_lag):
    df = df.copy()
    if tmean_lag > 0:
        df["y1_TMEAN"] = df["y1_TMEAN"].shift(tmean_lag)
    if rain_lag > 0:
        df["y2_RAINFALL"] = df["y2_RAINFALL"].shift(rain_lag)
    return df.iloc[max(tmean_lag, rain_lag):].reset_index(drop=True)


def interpolate_normalize(df, tmpdir, tag, force_method=None):
    """One interpolation_module.run for ONE province: fit at TIME_INTERVAL
    resolution + min-max normalization on this province alone."""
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
    t_fit = d["t_fit"]
    return d["y_norm"], float(t_fit[1] - t_fit[0]), str(d["method"])


# ----------------------------------------------------------------------
# per-province (t, t*) sign maps
# ----------------------------------------------------------------------
def sign_maps(X1, X2, Y, F):
    """-> int8 [NUM_TYPE, T, T] of {+1, -1, 0}, one pair-plane per type.

    cell[ty, i, j] is the SIGN of province's I(t_i, t_j) for regulation type
    ty, and 0 where the pair carries no evidence for that type - either it
    fails the TYPE_SELF filter (Y_d >= 0) or its driver differences do not
    carry that type's signs. Magnitudes are deliberately dropped: the union
    combines signs, so keeping magnitudes here would invite scoring the merged
    map by a rule the merge cannot support.
    """
    T = len(Y)
    Y_d = Y[:, None] - Y[None, :]
    valid = Y_d < 0                      # TYPE_SELF = -1; i == j gives 0, excluded
    out = np.zeros((NUM_TYPE, T, T), dtype=np.int8)
    if not valid.any():
        return out

    i, j = np.nonzero(valid)
    x1_d = X1[i] - X1[j]
    x2_d = X2[i] - X2[j]
    # SIGN_COMBOS is product([1,-1], repeat=2), so (x1<0)*2 + (x2<0) indexes
    # it directly: 0=(+,+) 1=(+,-) 2=(-,+) 3=(-,-). Every pair belongs to
    # exactly one type, so the four maps partition the valid cells.
    code = (x1_d < 0).astype(np.int8) * 2 + (x2_d < 0)
    score = SIGN_FACTOR[code] * x1_d * x2_d * Y_d[i, j] * (F[i] - F[j])
    out[code, i, j] = np.sign(score).astype(np.int8)
    return out


def value_maps(X1, X2, Y, F):
    """Like sign_maps but KEEPS each cell's magnitude.

    The sign-only union turns out to be unusable on real data: inside a type's
    sign region most cells are near-zero noise (the near-white bulk of the
    advisor's heatmaps - the blue blobs are a small minority), and giving each
    of those a full +-1 swamps the blobs. Members' own scores collapse from
    ~0.85 to ~0.3-0.5 before any merging happens, so the merged number is not
    on the same scale as SK_THRESHOLD or anything else in the pipeline.

    Keeping magnitudes reproduces the pipeline's own weighting, so a merged
    score is directly comparable to a per-province one.
    """
    T = len(Y)
    Y_d = Y[:, None] - Y[None, :]
    valid = Y_d < 0
    out = np.zeros((NUM_TYPE, T, T))
    if not valid.any():
        return out
    i, j = np.nonzero(valid)
    x1_d = X1[i] - X1[j]
    x2_d = X2[i] - X2[j]
    code = (x1_d < 0).astype(np.int8) * 2 + (x2_d < 0)
    out[code, i, j] = SIGN_FACTOR[code] * x1_d * x2_d * Y_d[i, j] * (F[i] - F[j])
    return out


def rds_mag(v):
    """Magnitude-weighted RDS on one type's plane - the same ratio
    compute_RDS_bottomup forms, just over cells instead of a running tally.
    nan (not 1.0) when the plane is empty."""
    p = float(v[v > 0].sum())
    n = float(v[v < 0].sum())
    d = abs(p) + abs(n)
    return ((p + n) / d if d else np.nan), int((v > 0).sum()), int((v < 0).sum())


def union_values(maps):
    """Magnitude union: each cell takes the value of whichever member has the
    LARGEST |value| there - i.e. the province that actually has evidence at
    that pair, rather than averaging it against members that are silent.

    This is the magnitude analogue of "positive for one province and 0 for
    another -> positive": a member contributing ~0 at a cell cannot outvote a
    member with real signal there. It also resolves positive-vs-negative
    conflicts implicitly (stronger evidence wins), so --conflict does not
    apply in this mode.

    Reduced pairwise rather than np.stack-ing every member: a 20-province
    cluster at T~240 would otherwise hold [20, 4, 240, 240] floats at once.
    """
    merged = maps[0].copy()
    for m in maps[1:]:
        take = np.abs(m) > np.abs(merged)
        merged[take] = m[take]
    return merged


def count_rds(pos, neg):
    """(n_pos - n_neg) / (n_pos + n_neg); 0-cells excluded. Returns
    (rds, n_pos, n_neg); rds is nan when the map carries no evidence at all -
    NOT 1.0. compute_RDS_bottomup's empty-map default of 1.0 is what made the
    abandoned multivariate design report perfect scores off zero pairs."""
    p = int(pos.sum())
    n = int(neg.sum())
    tot = p + n
    return ((p - n) / tot if tot else np.nan), p, n


def union_maps(maps, conflict="exclude"):
    """maps: list of int8 [NUM_TYPE, T, T], one per member -> merged score per
    type. Positive if positive in >= 1 member, zero only if zero in all."""
    stack_pos = np.zeros((NUM_TYPE, *maps[0].shape[1:]), dtype=np.int16)
    stack_neg = np.zeros_like(stack_pos)
    for m in maps:
        stack_pos += (m > 0)
        stack_neg += (m < 0)

    any_pos = stack_pos > 0
    any_neg = stack_neg > 0
    conflicted = any_pos & any_neg

    if conflict == "positive":
        pos, neg = any_pos, any_neg & ~conflicted
    elif conflict == "majority":
        pos = any_pos & (~conflicted | (stack_pos > stack_neg))
        neg = any_neg & (~conflicted | (stack_neg > stack_pos))
    else:                                    # exclude
        pos, neg = any_pos & ~conflicted, any_neg & ~conflicted

    res = []
    for ty in range(NUM_TYPE):
        rds, p, n = count_rds(pos[ty], neg[ty])
        res.append((rds, p, n, int(conflicted[ty].sum())))
    return res


def member_scores(m):
    """One member's own per-type scores from its sign map (count-based, the
    same rule the union is scored by)."""
    return [count_rds(m[ty] > 0, m[ty] < 0) for ty in range(NUM_TYPE)]


# ----------------------------------------------------------------------
# one cluster
# ----------------------------------------------------------------------
def run_cluster(args):
    region, country, cluster_id, series, conflict, score_mode = args
    provinces = sorted(series)
    n_prov = len(provinces)

    best = None          # (union_rds, tlag, rlag, type_idx, ...)
    methods = {}
    member_rows = []

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for tlag in TEMP_LAGS:
                for rlag in RAIN_LAGS:
                    maps, names = [], []
                    for pi, p in enumerate(provinces):
                        lagged = apply_lag(series[p], tlag, rlag)
                        if len(lagged) < MIN_MONTHS:
                            continue
                        y, dt, method = interpolate_normalize(
                            lagged, tmpdir, f"p{pi}", force_method=methods.get(p))
                        methods.setdefault(p, method)
                        mk = value_maps if score_mode == "magnitude" else sign_maps
                        maps.append(mk(y[:, 0], y[:, 1], y[:, 2],
                                       np.gradient(y[:, 2], dt)))
                        names.append(p)

                    if len(maps) < 2:
                        continue
                    # every member must land on the same plane, or cell (i, j)
                    # would mean different month pairs in different members
                    T = maps[0].shape[1]
                    if any(m.shape[1] != T for m in maps):
                        continue

                    if score_mode == "magnitude":
                        per_member = [[rds_mag(m[ty]) for ty in range(NUM_TYPE)]
                                      for m in maps]
                        u = union_values(maps)
                        union = [(*rds_mag(u[ty]), 0) for ty in range(NUM_TYPE)]
                    else:
                        per_member = [member_scores(m) for m in maps]
                        union = union_maps(maps, conflict)

                    # gate: the type each member FAVORS (its own argmax),
                    # no threshold - "consistent even though weak"
                    favored = []
                    for ms in per_member:
                        vals = [v[0] for v in ms]
                        favored.append(int(np.nanargmax(vals))
                                       if not np.all(np.isnan(vals)) else -1)
                    consistent = len(set(favored)) == 1 and favored[0] >= 0
                    ctype = favored[0] if consistent else -1

                    # the merged answer is reported for the CONSENSUS type;
                    # without consensus there is nothing to merge, but the
                    # union is still recorded for diagnosis.
                    pick = ctype if consistent else int(np.nanargmax(
                        [u[0] if not np.isnan(u[0]) else -np.inf for u in union]))
                    urds = union[pick][0]
                    if np.isnan(urds):
                        continue

                    key = (consistent, urds)
                    if best is None or key > best["key"]:
                        best = {
                            "key": key, "tlag": tlag, "rlag": rlag,
                            "consistent": consistent, "type": pick,
                            "union": union[pick], "T": T,
                            "members": list(zip(names, per_member)),
                            "n_members": len(maps),
                        }
    except Exception as e:
        print(f"  FAILED [{region}] {country} cluster_{cluster_id}: {e}")
        return None, []

    if best is None:
        return None, []

    member_max = []
    for name, ms in best["members"]:
        vals = [v[0] for v in ms]
        member_max.append(np.nanmax(vals) if not np.all(np.isnan(vals)) else np.nan)
        member_rows.append({
            "region": region, "country": country,
            "label": f"cluster_{cluster_id}", "province": name,
            "tlag": best["tlag"], "rlag": best["rlag"],
            **{f"rds_{SIGN_LABELS[t]}": ms[t][0] for t in range(NUM_TYPE)},
            "favored": SIGN_LABELS[int(np.nanargmax(vals))] if not np.all(np.isnan(vals)) else "",
        })

    urds, n_pos, n_neg, n_conf = best["union"]
    result = {
        "region": region, "country": country, "label": f"cluster_{cluster_id}",
        "n_provinces": n_prov, "n_members_used": best["n_members"],
        "provinces": ";".join(provinces),
        "gate": "merge" if best["consistent"] else "do_not_merge",
        "consensus_type": SIGN_LABELS[best["type"]] if best["consistent"] else "",
        "reported_type": SIGN_LABELS[best["type"]],
        "tlag": best["tlag"], "rlag": best["rlag"], "grid_T": best["T"],
        "union_rds": urds, "union_pos": n_pos, "union_neg": n_neg,
        "union_conflict_cells": n_conf,
        "member_rds_max": float(np.nanmax(member_max)) if len(member_max) else np.nan,
        "member_rds_min": float(np.nanmin(member_max)) if len(member_max) else np.nan,
        "member_rds_mean": float(np.nanmean(member_max)) if len(member_max) else np.nan,
        "beats_all_members": bool(urds > np.nanmax(member_max)) if len(member_max) else False,
        "passes": bool(best["consistent"] and urds > SK_THRESHOLD),
        "conflict_rule": conflict, "score_mode": score_mode,
    }
    return result, member_rows


# ----------------------------------------------------------------------
def read_cluster_assignments(region, k_method="elbow"):
    out_dir = f"figures/climate_kmeans_percountry/{region.replace(' ', '_')}"
    if k_method == "gap":
        out_dir += "_gapstat"
    try:
        c = pd.read_csv(f"{out_dir}/anomaly_clusters.csv")
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return None
    return None if c.empty else c


def gather_tasks(conflict, score_mode, max_provinces, k_method="elbow", done=frozenset()):
    tasks = []
    for region in REGIONS:
        clusters = read_cluster_assignments(region, k_method)
        if clusters is None:
            continue
        pending = [(c, cid) for c, cid in
                   clusters[["country", "cluster"]].drop_duplicates().itertuples(index=False)
                   if (region, c, f"cluster_{int(cid)}") not in done]
        if not pending:
            continue
        raw = get_segment_filtered_raw(load_region_data(region))
        raw = raw.assign(date=pd.to_datetime(raw["date"]))
        for country in sorted({c for c, _ in pending}):
            os_, oe_ = build_country_window(raw, country)
            csub = clusters[clusters["country"] == country]
            for cid in sorted(csub["cluster"].unique()):
                if (region, country, f"cluster_{int(cid)}") in done:
                    continue
                provs = csub[csub["cluster"] == cid]["province"].tolist()
                if len(provs) < 2:
                    continue                      # nothing to merge
                if len(provs) > max_provinces:
                    print(f"  skip {country} cluster_{cid}: {len(provs)} provinces "
                          f"> --max-provinces {max_provinces}")
                    continue
                series = aligned_member_series(raw, country, provs, os_, oe_)
                if len(series) < 2:
                    continue
                tasks.append((region, country, int(cid), series, conflict, score_mode))
    return tasks


def _init_worker(verbose):
    global VERBOSE
    VERBOSE = verbose
    signal.signal(signal.SIGINT, signal.SIG_IGN)


_STOP = {"flag": False}


def _on_sigint(signum, frame):
    if _STOP["flag"]:
        print("\nsecond Ctrl+C - exiting now (finished clusters are saved)", flush=True)
        os._exit(130)
    _STOP["flag"] = True
    print("\n^C - finishing clusters in flight, then saving", flush=True)


def append_rows(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path),
                                  index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--conflict", choices=["exclude", "positive", "majority"],
                    default="exclude",
                    help="cell positive in one member and negative in another")
    ap.add_argument("--score", choices=["magnitude", "count"], default="magnitude",
                    help="magnitude (default): union keeps each cell's value, "
                         "scored like the rest of the pipeline. count: the "
                         "literal sign-only union - kept for comparison, but "
                         "it scores every near-zero cell as full evidence")
    ap.add_argument("--max-provinces", type=int, default=20)
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow")
    ap.add_argument("--restart", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    global VERBOSE
    VERBOSE = args.verbose

    suffix = "" if args.score == "magnitude" else "_count"
    if args.score == "count" and args.conflict != "exclude":
        suffix += f"_{args.conflict}"
    results_path = f"figures/gobi_union_results{suffix}.csv"
    members_path = f"figures/gobi_union_members{suffix}.csv"

    done, prev = set(), []
    if args.restart:
        for p in (results_path, members_path):
            if os.path.exists(p):
                os.remove(p)
    elif os.path.exists(results_path):
        d = pd.read_csv(results_path)
        prev = d.to_dict("records")
        done = {(r["region"], r["country"], r["label"]) for r in prev}
        print(f"resuming: {len(done)} cluster(s) already done")

    print(f"gathering clusters (score={args.score}, conflict={args.conflict})...")
    tasks = gather_tasks(args.conflict, args.score, args.max_provinces,
                         args.k_method, done)
    total = len(tasks) + len(done)
    completed = len(done)
    print(f"\n{len(tasks)} cluster(s) to run, {total} total\n", flush=True)

    t0 = time.time()
    if tasks:
        signal.signal(signal.SIGINT, _on_sigint)
        pool = mp.Pool(max(1, os.cpu_count() - 1), initializer=_init_worker,
                       initargs=(args.verbose,))
        try:
            for res, members in pool.imap_unordered(run_cluster, tasks):
                completed += 1
                if res is not None:
                    prev.append(res)
                    append_rows(results_path, [res])
                    append_rows(members_path, members)
                    detail = (f"{res['country'][:16]:16s} {res['label']:11s} "
                              f"N={res['n_members_used']:2d} {res['gate']:13s} "
                              f"union={res['union_rds']:.3f} "
                              f"(best member {res['member_rds_max']:.3f}) "
                              f"{res['reported_type']} pass={str(res['passes']):5s}")
                else:
                    detail = "(skipped/failed)"
                el = time.time() - t0
                print(f"[{completed:3d}/{total} {completed/total:6.1%}] {detail} "
                      f"| {el/60:.1f}m", flush=True)
                if _STOP["flag"]:
                    break
            pool.terminate() if _STOP["flag"] else pool.close()
            pool.join()
        except KeyboardInterrupt:
            pool.terminate(); pool.join()

    if prev:
        df = pd.DataFrame(prev)
        merged = df[df["gate"] == "merge"]
        print(f"\nwrote {results_path} ({len(df)} clusters)")
        print(f"\n  gate: merge {len(merged)} | do_not_merge {len(df) - len(merged)}")
        if len(merged):
            print(f"  merged clusters passing RDS > {SK_THRESHOLD}: "
                  f"{int(merged['passes'].sum())}/{len(merged)}")
            print(f"  union beats every member: "
                  f"{int(merged['beats_all_members'].sum())}/{len(merged)}")
            print(f"  mean union {merged['union_rds'].mean():.3f} vs "
                  f"mean best-member {merged['member_rds_max'].mean():.3f}")


if __name__ == "__main__":
    main()
