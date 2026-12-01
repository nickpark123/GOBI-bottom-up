"""
Cluster provinces by their seasonal rain + temperature pattern using k-means,
following the regionalization approach in Zhang et al. (2016, J. Climate).

Each province is collapsed to its mean seasonal cycle - mean Jan, mean Feb,
... mean Dec - computed over its qualifying segment (see below). This
sidesteps the huge variation in how much history different provinces have
(from 1 month to 250+ months in this dataset): every province becomes an
equal-length 12-value curve regardless of window length or placement.

Pre-filter matches the rest of the GOBI pipeline's convention exactly
(segment_utils.best_segment, used throughout all_countries.py,
sk_lag_analysis.py, etc.) instead of an ad hoc rule: split each province's
history at any gap > 8 months, then take the most recent segment (falling
back to older ones) that has >= 24 months of data AND >= 50 total dengue
cases. A province with no qualifying segment is dropped entirely. Note this
means climatology is computed over that qualifying SEGMENT only, not
necessarily the province's entire multi-decade history.

Each province's own rain climatology is z-standardized (mean 0, var 1 across
its 12 months), and separately its own temp climatology too - so clustering
is driven by the SHAPE of the seasonal cycle (when it's wet/hot relative to
that province's own year) rather than absolute rainfall/temperature level or
amplitude. On standardized data, k-means with Euclidean distance is
equivalent to correlation-based clustering, per the paper. Rain's 12
standardized values and temp's 12 standardized values are concatenated into
one 24-value vector per province, so distance reflects both variables.

K-means gets many random initializations (n_init in the hundreds) since it's
sensitive to starting points, run across a range of k. k is NOT chosen by
silhouette - Zhang et al. don't use it. Instead, same as the paper:
"difference in minWSS" (an elbow-method extension) and the gap statistic
with its "difference in difference" extension (see kmeans_k_selection.py for
the exact definitions) are computed and reported for every k; the gap
statistic is treated as primary, matching the paper's final choice. For the
chosen k, also reports intra-cluster correlation (each province vs. its own
cluster's centroid - want high) and inter-cluster correlation (between
centroids - want low), matching the paper's evaluation approach.

Usage:
    python scripts/climate_kmeans_clustering.py "South America"
    python scripts/climate_kmeans_clustering.py "South America" --k 4

Writes into figures/climate_kmeans/<Region>/:
    province_clusters.csv       province -> assigned cluster, country
    cluster_centroids.csv       each cluster's mean standardized rain/temp curve
    k_selection.png             minWSS, difference in minWSS, and gap statistic vs k
    k_selection.csv             per-k: wss, diff_in_minwss, real/reference log_wss, gap, se
    clustered_series.png        every province's standardized curve, colored by cluster
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from sklearn.cluster import KMeans

from kmeans_k_selection import (
    K_RANGE, N_INIT_REAL as N_INIT, sweep_wss, difference_in_minwss,
    gap_statistic, select_k_gap,
)
from segment_utils import best_segment, GAP_THRESHOLD, MIN_TOTAL_CASES, MIN_MONTHS

MONTHS = list(range(1, 13))
MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
RANDOM_STATE = 0


def load_region_data(region):
    """province -> DataFrame of all raw monthly rows, across every country
    file in the region (skips '(excluded)' country folders)."""
    frames = []
    for f in glob.glob(f"Time_series/{region}/*/data.csv"):
        country_dir = os.path.basename(os.path.dirname(f))
        if "excluded" in country_dir.lower():
            continue
        d = pd.read_csv(f, usecols=["country", "province", "year", "month", "date",
                                     "tmean", "total_prec", "total_cases"])
        # the folder name (matches build_map_data.ISO3's key convention) sometimes
        # differs from the CSV's own "country" column (e.g. folder
        # LAO_PEOPLES_DEMOCRATIC_REPUBLIC vs CSV value "LAO PEOPLE'S DEMOCRATIC
        # REPUBLIC") - use the folder name so downstream ISO3/boundary lookups work
        d["country"] = country_dir
        frames.append(d)
    if not frames:
        raise SystemExit(f"no data.csv files found for region '{region}'")
    return pd.concat(frames, ignore_index=True)


def get_segment_filtered_raw(raw, min_months=MIN_MONTHS, min_cases=MIN_TOTAL_CASES,
                              gap_threshold=GAP_THRESHOLD):
    """restricts every province down to its qualifying segment only (same
    rule as the rest of the GOBI pipeline - segment_utils.best_segment):
    split at any gap > gap_threshold months, keep the most recent segment
    (falling back to older ones) with >= min_months of data AND
    >= min_cases total dengue cases. Provinces with no qualifying segment
    are dropped entirely. Everything downstream (climatology, windows,
    anomaly clustering) should be built on this filtered frame, not the raw
    one, so they all agree on what each province's usable history is."""
    kept = []
    for (country, province), g in raw.groupby(["country", "province"]):
        seg = best_segment(g, min_months=min_months, min_cases=min_cases,
                            gap_threshold=gap_threshold)
        if seg is not None:
            kept.append(seg)
    if not kept:
        return raw.iloc[0:0]
    return pd.concat(kept, ignore_index=True)


def build_climatology(raw):
    """province -> (rain_12, temp_12) mean-per-calendar-month curves,
    computed over each province's qualifying segment (see
    get_segment_filtered_raw). raw is segment-filtered internally, so this
    can be called on the original load_region_data() output directly.

    best_segment only checks length and case count, not calendar-month
    coverage - it wasn't designed to guarantee that (the original GOBI
    pipeline works month-by-month, not off a 12-month climatology curve).
    A segment can clear the 24-month bar and still happen to skip a whole
    calendar month (e.g. a 25-month segment missing every October), which
    would silently produce a NaN in the climatology - so that check is
    still needed here specifically, on top of the segment filter."""
    raw = get_segment_filtered_raw(raw)
    records = []
    for (country, province), g in raw.groupby(["country", "province"]):
        month_counts = g.groupby("month").size()
        if set(MONTHS) - set(month_counts.index):
            continue  # segment qualifies by length/cases but misses a calendar month
        rain = g.groupby("month")["total_prec"].mean().reindex(MONTHS).values
        temp = g.groupby("month")["tmean"].mean().reindex(MONTHS).values
        records.append({"country": country, "province": province,
                         "rain": rain, "temp": temp, "n_obs": len(g)})
    return records


def zscore(x):
    std = x.std()
    return (x - x.mean()) / std if std > 0 else np.zeros_like(x)


def build_feature_matrix(records, features="both"):
    """standardize each province's own rain curve and own temp curve
    separately (mean 0, var 1 across its 12 months). features="both"
    concatenates both into one 24-value vector per province; "rain" or
    "temp" uses only that variable's 12 values (still computes and stores
    both _z curves either way, for plotting)."""
    feats = []
    for r in records:
        rain_z = zscore(r["rain"])
        temp_z = zscore(r["temp"])
        r["rain_z"], r["temp_z"] = rain_z, temp_z
        if features == "rain":
            feats.append(rain_z)
        elif features == "temp":
            feats.append(temp_z)
        else:
            feats.append(np.concatenate([rain_z, temp_z]))
    return np.array(feats)


def fit_k(X, k):
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)


def cluster_correlations(X, labels, centroids):
    """intra: each member's correlation with its own cluster centroid (want
    high). inter: correlation between every pair of cluster centroids (want
    low)."""
    intra = []
    for i, lab in enumerate(labels):
        r = np.corrcoef(X[i], centroids[lab])[0, 1]
        intra.append(r)
    k = len(centroids)
    inter = []
    for a in range(k):
        for b in range(a + 1, k):
            inter.append(np.corrcoef(centroids[a], centroids[b])[0, 1])
    return np.array(intra), np.array(inter)


def plot_k_selection(ks, wss, gap_ks, gaps, ses, out_path, region):
    """matches Zhang et al.'s Fig. 8 (minWSS + difference in minWSS) and
    Fig. 9a/b (gap statistic), side by side instead of silhouette."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(ks, wss, marker="o")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("within-cluster sum of squares (WSS)")
    axes[0].set_title("elbow (minWSS)")

    d = [wss[i - 1] - wss[i] for i in range(1, len(ks))]
    axes[1].plot(ks[1:], d, marker="o", color="seagreen")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("WSS(k-1) - WSS(k)")
    axes[1].set_title("difference in minWSS")

    gap_vals = [gaps[k] for k in gap_ks]
    se_vals = [ses[k] for k in gap_ks]
    axes[2].errorbar(gap_ks, gap_vals, yerr=se_vals, marker="o", color="darkorange", capsize=3)
    axes[2].set_xlabel("k")
    axes[2].set_ylabel("gap statistic")
    axes[2].set_title("gap statistic")

    fig.suptitle(f"{region}: choosing k (Zhang et al. 2016 method)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_clustered_series(records, labels, k, out_path, region, features="both"):
    vars_to_plot = ["rain", "temp"] if features == "both" else [features]
    fig, axes = plt.subplots(len(vars_to_plot), 1, figsize=(9, 4 * len(vars_to_plot)),
                              sharex=True, squeeze=False)
    axes = axes[:, 0]
    colors = matplotlib.colormaps.get_cmap("tab10").resampled(k)
    for i, r in enumerate(records):
        c = colors(labels[i])
        for ax, var in zip(axes, vars_to_plot):
            ax.plot(MONTH_LABELS, r[f"{var}_z"], color=c, alpha=0.6, linewidth=1)
    for ax, var in zip(axes, vars_to_plot):
        ax.set_title(f"{var} (standardized per province)")
    axes[-1].set_xlabel("month")
    handles = [plt.Line2D([0], [0], color=colors(c), lw=2, label=f"cluster {c}")
               for c in range(k)]
    axes[0].legend(handles=handles, fontsize=8, loc="upper right")
    fig.suptitle(f"{region}: seasonal cycles by cluster (k={k}, features={features})")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--k", type=int, default=None,
                     help="cluster count to use for final assignment (default: gap statistic)")
    ap.add_argument("--features", choices=["both", "rain", "temp"], default="both",
                     help="which variable(s) drive the clustering distance (default: both)")
    ap.add_argument("--out-suffix", default="",
                     help="appended to the output folder name, e.g. '_rainonly'")
    args = ap.parse_args()

    out_dir = f"figures/climate_kmeans/{args.region.replace(' ', '_')}{args.out_suffix}"
    os.makedirs(out_dir, exist_ok=True)

    raw = load_region_data(args.region)
    records = build_climatology(raw)
    n_total = raw.groupby(["country", "province"]).ngroups
    print(f"{args.region}: {len(records)}/{n_total} provinces have a qualifying segment "
          f"(gap-split at >{GAP_THRESHOLD}mo, >= {MIN_MONTHS}mo, >= {MIN_TOTAL_CASES} cases) "
          f"- using those.")

    X = build_feature_matrix(records, args.features)

    ks, wss = sweep_wss(X)
    d, dd, elbow_k = difference_in_minwss(ks, wss)
    print("k    WSS           diff-in-minWSS")
    for i, k in enumerate(ks):
        dstr = f"{d[k]:.2f}" if k in d else "-"
        print(f"{k:<5}{wss[i]:<14.2f}{dstr}")
    print(f"difference-in-minWSS recommends k={elbow_k} (sharpest downward elbow)")

    print(f"\nrunning gap statistic ({100} reference datasets per k)...")
    gap_ks, gaps, ses, real_log_wss, ref_log_wss_mean = gap_statistic(X)
    gap_k, gap_method = select_k_gap(gap_ks, gaps, ses)
    print("k    gap        se")
    for k in gap_ks:
        print(f"{k:<5}{gaps[k]:<11.3f}{ses[k]:.3f}")
    print(f"gap statistic recommends k={gap_k} ({gap_method}, reference only)")

    # elbow_k decides k directly - across every region run so far, gap statistic
    # recommended MORE clusters than elbow_k in 18/18 countries tested (never fewer),
    # and agreed within tolerance in only 2/18. The paper only needed the gap statistic
    # because its own elbow method failed outright (7320 grid cells produced too smooth
    # a WSS curve for any elbow to show); with far fewer objects to cluster here, the
    # elbow method shows a real, distinct elbow, so that extension isn't needed.

    plot_k_selection(ks, wss, gap_ks, gaps, ses, f"{out_dir}/k_selection.png", args.region)

    k_selection_rows = []
    for i, kk in enumerate(ks):
        k_selection_rows.append({
            "k": kk, "wss": wss[i], "diff_in_minwss": d.get(kk),
            "real_log_wss": real_log_wss.get(kk), "ref_log_wss_mean": ref_log_wss_mean.get(kk),
            "gap": gaps.get(kk), "se": ses.get(kk),
        })
    pd.DataFrame(k_selection_rows).to_csv(f"{out_dir}/k_selection.csv", index=False)

    k = args.k or elbow_k
    print(f"\nusing k={k}" + ("" if args.k else " (difference-in-minWSS)"))

    km = fit_k(X, k)
    labels = km.labels_
    intra, inter = cluster_correlations(X, labels, km.cluster_centers_)
    print(f"intra-cluster correlation (member vs. own centroid): "
          f"mean={intra.mean():.3f}, min={intra.min():.3f}")
    print(f"inter-cluster correlation (centroid vs. centroid):   "
          f"mean={inter.mean():.3f}, max={inter.max():.3f}")

    plot_clustered_series(records, labels, k, f"{out_dir}/clustered_series.png",
                          args.region, args.features)

    assign_rows = []
    for r, lab, corr in zip(records, labels, intra):
        assign_rows.append({"country": r["country"], "province": r["province"],
                             "n_obs": r["n_obs"], "cluster": int(lab),
                             "corr_with_centroid": corr})
    pd.DataFrame(assign_rows).to_csv(f"{out_dir}/province_clusters.csv", index=False)

    centroid_rows = []
    for c in range(k):
        row = {"cluster": c, "n_members": int(np.sum(labels == c))}
        centroid = km.cluster_centers_[c]
        if args.features in ("both", "rain"):
            rain_part = centroid[:12]
            for m, v in zip(MONTH_LABELS, rain_part):
                row[f"rain_z_{m}"] = v
        if args.features == "both":
            for m, v in zip(MONTH_LABELS, centroid[12:]):
                row[f"temp_z_{m}"] = v
        elif args.features == "temp":
            for m, v in zip(MONTH_LABELS, centroid):
                row[f"temp_z_{m}"] = v
        centroid_rows.append(row)
    pd.DataFrame(centroid_rows).to_csv(f"{out_dir}/cluster_centroids.csv", index=False)

    print(f"\nwrote {out_dir}/province_clusters.csv, cluster_centroids.csv, "
          f"k_selection.png, k_selection.csv, clustered_series.png")


if __name__ == "__main__":
    main()
