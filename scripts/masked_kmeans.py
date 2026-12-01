"""
k-means variant for feature vectors with some NaN entries (a province with a
handful of real missing months) - never fills or guesses a value for a
missing entry. Follows Zhang et al.'s method as closely as a missing-data
problem allows (same overall WSS/gap-statistic structure) - the changes:

  - distance between a point and a centroid is the MEAN squared difference
    over only the dimensions where BOTH have a real value (not the sum) -
    the paper's data never had missing months, so this choice doesn't come
    from the paper; it's needed here specifically so a gappier province
    isn't artificially "closer" to everything just from having fewer terms
    in its distance sum.
  - a centroid's value at each dimension is the mean of only the members
    that have a real (non-NaN) value there - a missing month never drags a
    centroid toward some filled-in guess.

Vectorized (numpy broadcasting computes all point-to-centroid distances at
once, not a Python loop per pair) and parallelized (the gap statistic's 100
independent reference-dataset fits run across worker processes) - see
N_WORKERS below.

This is plain Lloyd's-algorithm k-means (assign to nearest centroid, update
centroids, repeat) with those two changes - nothing else about the method is
different. See kmeans_k_selection.py for the sibling functions (sweep_wss,
gap_statistic, etc.) that work on complete data; this module's job is to
make those concepts safe to use on data with NaNs.
"""
import os
import multiprocessing as mp

import numpy as np

N_INIT_DEFAULT = 50
N_WORKERS = max(1, (os.cpu_count() or 2) - 1)


def nan_zscore(x):
    """same as climate_kmeans_clustering.zscore but mean/std are computed only
    from the real (non-NaN) entries - missing months stay NaN, they're never
    given a value, just excluded from the mean/std calculation itself."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        mean, std = np.nanmean(x), np.nanstd(x)
    if std > 0:
        return (x - mean) / std
    return np.where(np.isnan(x), np.nan, 0.0)  # keep NaN positions NaN, not a fake 0


def masked_sq_distance(a, b):
    """single-pair version (used only for the k-means++ seeding step, which
    picks one new centroid at a time) - mean squared difference over
    dimensions where both a and b are real."""
    valid = ~np.isnan(a) & ~np.isnan(b)
    n = valid.sum()
    if n == 0:
        return np.inf
    diff = a[valid] - b[valid]
    return float(np.sum(diff * diff) / n)


def masked_sq_distance_matrix(X, C):
    """vectorized: mean squared distance from every row of X (n,d) to every
    row of C (k,d) at once, ignoring NaN entries - returns (n,k). Replaces
    what would otherwise be an n*k Python double loop of masked_sq_distance
    calls with numpy broadcasting over the whole (n,k,d) cube at once."""
    diff = X[:, None, :] - C[None, :, :]              # (n,k,d)
    valid = ~np.isnan(X)[:, None, :] & ~np.isnan(C)[None, :, :]  # (n,k,d)
    sq = np.where(valid, diff * diff, 0.0)
    counts = valid.sum(axis=2)                        # (n,k)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = np.where(counts > 0, sq.sum(axis=2) / np.maximum(counts, 1), np.inf)
    return dist


def _assign(X, centroids):
    dist = masked_sq_distance_matrix(X, centroids)
    labels = np.argmin(dist, axis=1)
    inertia = float(np.sum(dist[np.arange(len(X)), labels]))
    return labels, inertia


def _update_centroids(X, labels, k, prev_centroids):
    d = X.shape[1]
    centroids = np.empty((k, d))
    for j in range(k):
        members = X[labels == j]
        if len(members) == 0:
            centroids[j] = prev_centroids[j]  # empty cluster - leave it where it was
            continue
        with np.errstate(invalid="ignore"):
            col_mean = np.nanmean(members, axis=0)
        # a dimension where NO member has a real value - keep the old centroid
        # value there rather than introduce a NaN into the centroid itself
        nan_cols = np.isnan(col_mean)
        col_mean[nan_cols] = prev_centroids[j][nan_cols]
        centroids[j] = col_mean
    return centroids


def _kmeanspp_init(X, k, rng):
    """same idea sklearn's KMeans uses by default: pick the first center
    uniformly at random, then each next center is picked randomly with
    probability proportional to its squared (masked) distance to the nearest
    center already chosen - far-away points are more likely to be picked,
    which spreads the starting centers apart instead of letting them land
    close together by chance. That spread is what keeps the search from
    settling into a degenerate answer (e.g. several near-empty clusters)."""
    n = len(X)
    centroids = np.empty((k, X.shape[1]))
    first = rng.randint(n)
    centroids[0] = X[first]
    closest_dist = masked_sq_distance_matrix(X, centroids[0:1])[:, 0]
    for j in range(1, k):
        total = closest_dist.sum()
        if not np.isfinite(total) or total <= 0:
            probs = np.ones(n) / n
        else:
            probs = closest_dist / total
        next_idx = rng.choice(n, p=probs)
        centroids[j] = X[next_idx]
        new_dist = masked_sq_distance_matrix(X, centroids[j:j + 1])[:, 0]
        closest_dist = np.minimum(closest_dist, new_dist)

    # any NaN in a picked centroid row would propagate - fill just for
    # initialization with that dimension's global mean (real values only)
    with np.errstate(invalid="ignore"):
        global_mean = np.nanmean(X, axis=0)
    for c in centroids:
        nan_cols = np.isnan(c)
        c[nan_cols] = global_mean[nan_cols]
    return centroids


def _single_run(X, k, rng, max_iter=100):
    centroids = _kmeanspp_init(X, k, rng)
    labels = None
    for _ in range(max_iter):
        new_labels, inertia = _assign(X, centroids)
        if labels is not None and np.array_equal(new_labels, labels):
            labels = new_labels
            break
        labels = new_labels
        centroids = _update_centroids(X, labels, k, centroids)
    else:
        _, inertia = _assign(X, centroids)
    return labels, centroids, inertia


def masked_kmeans(X, k, n_init=N_INIT_DEFAULT, random_state=0):
    """same Lloyd's-algorithm structure as sklearn's KMeans - assign, update,
    repeat, keep the lowest-inertia run out of n_init random restarts - just
    with NaN-aware distance/centroid steps substituted in. Each restart is
    cheap after vectorizing _assign, so this stays single-process; the real
    parallelization payoff is the gap statistic's 100 reference datasets
    (see masked_gap_statistic)."""
    rng = np.random.RandomState(random_state)
    best = None
    for i in range(n_init):
        labels, centroids, inertia = _single_run(X, k, rng)
        if best is None or inertia < best[2]:
            best = (labels, centroids, inertia)
    return best  # (labels, centroids, inertia)


def masked_wss(X, k, n_init=N_INIT_DEFAULT, random_state=0):
    if k == 1:
        with np.errstate(invalid="ignore"):
            center = np.nanmean(X, axis=0)
        dist = masked_sq_distance_matrix(X, center[None, :])[:, 0]
        return float(np.sum(dist))
    _, _, inertia = masked_kmeans(X, k, n_init=n_init, random_state=random_state)
    return inertia


def masked_sweep_wss(X, k_range, n_init=N_INIT_DEFAULT, random_state=0):
    """mirrors kmeans_k_selection.sweep_wss's signature (returns ks, wss) so
    the same difference_in_minwss() function works on either."""
    ks = list(k_range)
    return ks, [masked_wss(X, k, n_init=n_init, random_state=random_state) for k in ks]


def _reference_task(args):
    """one independent unit of work for the process pool: build ONE reference
    (no-structure) dataset with the same shape/missingness as the real data,
    and compute its log(WSS) at every k in ks. Runs in a worker process."""
    seed, mins, maxs, nan_mask, ks, n_init_ref = args
    rng = np.random.RandomState(seed)
    ref = rng.uniform(mins, maxs, size=nan_mask.shape)
    ref[nan_mask] = np.nan
    return {k: np.log(masked_wss(ref, k, n_init_ref, seed)) for k in ks}


def masked_gap_statistic(X, k_range, B=100, n_init_real=N_INIT_DEFAULT,
                          n_init_ref=15, random_state=0, n_workers=N_WORKERS):
    """same idea as kmeans_k_selection.gap_statistic, but the reference
    (no-structure) datasets must carry the SAME missingness pattern as the
    real data - only the *observed* values are randomized, not which entries
    are missing - otherwise the comparison isn't fair (a reference with no
    missing data at all would have a systematically different WSS just from
    that, unrelated to real cluster structure).

    The B reference datasets are fully independent of each other, so they're
    the actual parallelization target here (not the n_init restarts within a
    single fit, which are cheap after vectorizing the distance calculation) -
    dispatched across a process pool, one reference dataset per task."""
    ks = list(k_range)
    real_log_wss = {k: np.log(masked_wss(X, k, n_init_real, random_state)) for k in ks}

    with np.errstate(invalid="ignore"):
        mins = np.nanmin(X, axis=0)
        maxs = np.nanmax(X, axis=0)
    nan_mask = np.isnan(X)
    # a dimension where EVERY province is missing (nanmin/nanmax -> NaN) would
    # crash rng.uniform below - but that whole column is masked to NaN again
    # right after sampling anyway (nan_mask is all-True there), so the actual
    # placeholder value never matters; just needs to be a finite number
    all_missing = np.isnan(mins)
    if all_missing.any():
        mins = np.where(all_missing, 0.0, mins)
        maxs = np.where(all_missing, 1.0, maxs)

    rng = np.random.RandomState(random_state)
    seeds = [int(s) for s in rng.randint(0, 2**31 - 1, size=B)]
    tasks = [(seed, mins, maxs, nan_mask, ks, n_init_ref) for seed in seeds]

    if n_workers > 1 and B > 1:
        with mp.get_context("fork").Pool(min(n_workers, B)) as pool:
            results = pool.map(_reference_task, tasks)
    else:
        results = [_reference_task(t) for t in tasks]

    ref_log_wss = {k: np.array([r[k] for r in results]) for k in ks}

    gaps, ses, ref_log_wss_mean = {}, {}, {}
    for k in ks:
        vals = ref_log_wss[k]
        ref_log_wss_mean[k] = float(vals.mean())
        gaps[k] = float(vals.mean() - real_log_wss[k])
        sd = float(vals.std())
        ses[k] = float(sd * np.sqrt(1 + 1 / B))
    return ks, gaps, ses, real_log_wss, ref_log_wss_mean


def masked_cluster_correlations(X, labels, centroids):
    """intra: each member's correlation with its own cluster centroid, over
    dimensions where both are real. inter: correlation between centroids
    (centroids are always fully real by construction, see _update_centroids)."""
    intra = []
    for i, lab in enumerate(labels):
        x, c = X[i], centroids[lab]
        valid = ~np.isnan(x) & ~np.isnan(c)
        if valid.sum() < 2:
            intra.append(np.nan)
            continue
        intra.append(float(np.corrcoef(x[valid], c[valid])[0, 1]))
    k = len(centroids)
    inter = []
    for a in range(k):
        for b in range(a + 1, k):
            inter.append(float(np.corrcoef(centroids[a], centroids[b])[0, 1]))
    return np.array(intra), np.array(inter)
