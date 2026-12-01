"""
Anomaly-based climate clustering, done PER COUNTRY instead of across a whole
region. Motivation: the region-wide version (climate_kmeans_anomaly_clustering.py)
found that overlap problems come from whole COUNTRIES having different national
data-collection eras (e.g. all of Venezuela's provinces stop in 2005, all of
Peru's around 2013) - provinces within the SAME country, by contrast, are
usually collected on the same schedule. So instead of hunting for one shared
window across many countries (and sacrificing whole countries to get it),
find a shared window separately within each country - much less should need
to be thrown away, and it sidesteps needing to avoid averaging across a
patchwork of different countries' collection windows.

Pre-filter matches the rest of the project's convention (segment_utils.
best_segment, same as climate_kmeans_clustering.py and
climate_kmeans_anomaly_clustering.py): split each province's history at any
gap > 8 months, keep the most recent qualifying segment (falling back to
older ones) with >= 24 months of data AND >= 50 total dengue cases. A
province clearing that bar still needs a gap-free-enough stretch inside the
country's shared window to actually get clustered (a single gap episode of
4+ months excludes it, shorter gaps are handled by masked k-means instead of
being interpolated) - if it doesn't clear that, it's marked "gappy" (shown
grey on the map). Only provinces with no qualifying segment at all, or no
data, count as "none" (shown white).

For each country with enough qualifying provinces (>= MIN_PROVINCES):
  1) find that country's own province-level data windows, and the overlap
     across just its own provinces (drop single worst-overlapping outlier
     provinces if the naive overlap is degenerate - this is now a plain
     per-province search, not a whole-country search, since we're already
     inside one country);
  2) if a workable window results, deseasonalize each gap-free province in
     that window (subtract its own per-calendar-month mean within the
     window), standardize, and cluster the anomaly series;
  3) choose k the same way as the other clustering scripts - Zhang et al.'s
     difference-in-minWSS and gap statistic/difference-in-difference, not
     silhouette - capped to a sensible range given how many provinces the
     country has.

Usage:
    python scripts/climate_kmeans_percountry_anomaly.py "Southeast Asia"

Writes into figures/climate_kmeans_percountry/<Region>/:
    per_country_summary.txt       window found, k chosen, per country
    anomaly_clusters.csv          country, province, cluster, corr_with_centroid
    province_status.csv           country, province, status (clustered/gappy)
    <Country>_k_selection.png     one per country with a workable window
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from climate_kmeans_clustering import load_region_data, get_segment_filtered_raw
from climate_kmeans_anomaly_clustering import province_windows, overlap_of, build_anomaly_features
from kmeans_k_selection import difference_in_minwss, select_k_gap
from masked_kmeans import (
    nan_zscore, masked_kmeans, masked_sweep_wss, masked_gap_statistic, masked_cluster_correlations,
)

MIN_PROVINCES = 5        # skip countries with too few provinces to cluster meaningfully
MIN_OVERLAP_MONTHS = 24  # ~2 years - more lenient than the region-wide 5yr bar, since
                          # per-country windows are usually already fairly consistent
MAX_K = 15  # ceiling only - actual cap per country is min(MAX_K, n_provinces - 1),
            # so a small country (e.g. 9 provinces) still naturally caps near 8,
            # while a large country (15+ provinces) isn't held down to 8 too
def per_country_overlap(windows_df, min_months=MIN_OVERLAP_MONTHS, max_drops=None):
    """single-province greedy drop search, scoped to one country's provinces
    only (no country-combo search needed - we're already inside one country)."""
    remaining = {r.province: (r.start, r.end) for r in windows_df.itertuples()}
    if max_drops is None:
        max_drops = max(0, len(remaining) - MIN_PROVINCES)
    dropped = []
    for _ in range(max_drops + 1):
        starts = {k: v[0] for k, v in remaining.items()}
        ends = {k: v[1] for k, v in remaining.items()}
        os_, oe_ = max(starts.values()), min(ends.values())
        om = (oe_.year - os_.year) * 12 + (oe_.month - os_.month) + 1
        if om >= min_months or len(remaining) <= MIN_PROVINCES:
            return os_, oe_, om, list(remaining.keys()), dropped
        blockers = [k for k in remaining if starts[k] == os_ or ends[k] == oe_]
        best_gain, best_key = -10**9, None
        for key in blockers:
            trial = {k: v for k, v in remaining.items() if k != key}
            ts = [v[0] for v in trial.values()]
            te = [v[1] for v in trial.values()]
            os2, oe2 = max(ts), min(te)
            om2 = (oe2.year - os2.year) * 12 + (oe2.month - os2.month) + 1
            if om2 > best_gain:
                best_gain, best_key = om2, key
        dropped.append(best_key)
        del remaining[best_key]
    os_, oe_, om = overlap_of(pd.DataFrame(
        [{"start": v[0], "end": v[1]} for v in remaining.values()]))
    return os_, oe_, om, list(remaining.keys()), dropped


def build_anomaly_matrix(records):
    """NaN-aware standardization - a province's real missing months stay NaN,
    never filled; masked_kmeans clusters this, not sklearn's KMeans."""
    feats = []
    for r in records:
        rain_z = nan_zscore(r["rain_anom"])
        temp_z = nan_zscore(r["temp_anom"])
        r["rain_anom_z"], r["temp_anom_z"] = rain_z, temp_z
        feats.append(np.concatenate([rain_z, temp_z]))
    return np.array(feats)


def plot_k_selection(ks, wss, gap_ks, gaps, ses, out_path, country):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].plot(ks, wss, marker="o")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("WSS"); axes[0].set_title("elbow (minWSS)")
    d = [wss[i - 1] - wss[i] for i in range(1, len(ks))]
    axes[1].plot(ks[1:], d, marker="o", color="seagreen")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("WSS(k-1) - WSS(k)")
    axes[1].set_title("difference in minWSS")
    gap_vals = [gaps[k] for k in gap_ks]
    se_vals = [ses[k] for k in gap_ks]
    axes[2].errorbar(gap_ks, gap_vals, yerr=se_vals, marker="o", color="darkorange", capsize=3)
    axes[2].set_xlabel("k"); axes[2].set_ylabel("gap statistic"); axes[2].set_title("gap statistic")
    fig.suptitle(f"{country}: anomaly clustering - choosing k")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "Southeast Asia" (quote it)')
    ap.add_argument("--k-method", choices=["elbow", "gap"], default="elbow",
                     help="which method decides k: difference-in-minWSS (default, the one "
                          "actually used) or gap statistic/difference-in-difference (kept "
                          "only for side-by-side comparison - see kmeans_k_selection.py for "
                          "why elbow is preferred on this dataset). Writes to a separate "
                          "'_gapstat' output folder so it never overwrites the real results.")
    ap.add_argument("--features", choices=["anomaly", "raw"], default="anomaly",
                     help="'anomaly' (default): deseasonalize each province first (subtract "
                          "its own per-calendar-month mean), then standardize - clusters by "
                          "year-to-year co-movement. 'raw': skip deseasonalizing, standardize "
                          "the raw monthly values directly - clusters mostly by seasonal shape "
                          "instead, since that dominates variance in monthly data (kept for "
                          "side-by-side comparison). Writes to a separate '_rawstd' output "
                          "folder so it never overwrites the real (anomaly) results.")
    args = ap.parse_args()

    out_dir = f"figures/climate_kmeans_percountry/{args.region.replace(' ', '_')}"
    if args.k_method == "gap":
        out_dir += "_gapstat"
    if args.features == "raw":
        out_dir += "_rawstd"
    os.makedirs(out_dir, exist_ok=True)

    raw = load_region_data(args.region)
    raw = get_segment_filtered_raw(raw)  # gap-split at >8mo, >=24mo per segment, >=50 cases -
                                         # same filter as climate_kmeans_clustering.py and
                                         # climate_kmeans_anomaly_clustering.py, not simple_filter
    qualifying = {key for key in raw.groupby(["country", "province"]).groups}
    windows = province_windows(raw, qualifying)
    non_cl = windows[~windows["is_country_level"]]
    status_rows = []  # every qualifying province ends up "clustered" or "gappy" here

    lines = []
    p = lines.append
    p(f"{args.region}: per-country anomaly clustering")
    p(f"(min {MIN_PROVINCES} provinces per country, min {MIN_OVERLAP_MONTHS}mo shared "
      f"window, k up to {MAX_K})")
    p("")

    all_assign_rows = []
    for country in sorted(non_cl["country"].unique()):
        cdf = non_cl[non_cl["country"] == country]
        p(f"=== {country} ({len(cdf)} qualifying provinces) ===")
        if len(cdf) < MIN_PROVINCES:
            p(f"  skipped - fewer than {MIN_PROVINCES} qualifying provinces")
            for prov in cdf["province"]:
                status_rows.append({"country": country, "province": prov, "status": "gappy"})
            p("")
            continue

        os_, oe_, om, kept, dropped = per_country_overlap(cdf)
        p(f"  shared window: {os_.date()} to {oe_.date()} = {om} months ({om/12:.1f} yrs), "
          f"{len(kept)}/{len(cdf)} provinces kept")
        if dropped:
            p(f"  dropped as outliers: {', '.join(dropped)}")
            for prov in dropped:
                status_rows.append({"country": country, "province": prov, "status": "gappy"})
        if om < MIN_OVERLAP_MONTHS:
            p(f"  no workable window (< {MIN_OVERLAP_MONTHS} months) - skipping clustering")
            for prov in kept:
                status_rows.append({"country": country, "province": prov, "status": "gappy"})
            p("")
            continue

        # max_episode_months=3: a province is excluded (shown grey) if ANY single
        # continuous gap episode is 4+ months; episodes of <=3 months are kept as
        # real NaN gaps and handled by masked_kmeans, not interpolated
        anomaly_records = build_anomaly_features(raw, os_, oe_, max_episode_months=3,
                                                  deseasonalize=(args.features == "anomaly"))
        anomaly_records = [r for r in anomaly_records if r["country"] == country]
        clustered_provs = {r["province"] for r in anomaly_records}
        for prov in kept:
            if prov not in clustered_provs:
                status_rows.append({"country": country, "province": prov, "status": "gappy"})
        if len(anomaly_records) < MIN_PROVINCES:
            p(f"  only {len(anomaly_records)} provinces have gap-free coverage in the "
              f"window - skipping clustering")
            for prov in clustered_provs:
                status_rows.append({"country": country, "province": prov, "status": "gappy"})
            p("")
            continue

        X = build_anomaly_matrix(anomaly_records)
        k_max = min(MAX_K, len(anomaly_records) - 1)
        k_range = range(1, k_max + 1)

        ks, wss = masked_sweep_wss(X, k_range)
        d, dd, elbow_k = difference_in_minwss(ks, wss)
        gap_ks, gaps, ses, _, _ = masked_gap_statistic(X, k_range)
        gap_k, gap_method = select_k_gap(gap_ks, gaps, ses)
        # elbow_k decides k by default (gap statistic reported for reference only) - across
        # all 9 regions, gap statistic recommended MORE clusters than elbow_k in 18/18
        # countries, never fewer, and agreed (within tolerance) in only 2/18. The paper
        # only needed the gap statistic because its elbow method failed outright (7320
        # grid cells produced too smooth a WSS curve for any elbow to show); our per-country
        # data (8-50 provinces) is small enough that the elbow method shows a real, distinct
        # elbow, so the extension the paper built for its own failure case isn't needed here.
        # --k-method gap overrides this for side-by-side comparison only.
        k = gap_k if args.k_method == "gap" else elbow_k

        plot_k_selection(ks, wss, gap_ks, gaps, ses,
                          f"{out_dir}/{country.replace(' ', '_')}_k_selection.png", country)

        labels, centroids, _ = masked_kmeans(X, k, random_state=0)
        intra, inter = masked_cluster_correlations(X, labels, centroids)

        p(f"  {len(anomaly_records)} provinces clustered, k range tested 1-{k_max}")
        used_tag = lambda m: " (used)" if args.k_method == m else ""
        p(f"  difference-in-minWSS recommends k={elbow_k}{used_tag('elbow')}; gap statistic "
          f"recommends k={gap_k}{used_tag('gap')} ({gap_method})")
        p(f"  intra-cluster correlation: mean={np.nanmean(intra):.3f}, min={np.nanmin(intra):.3f}")
        if len(inter):
            p(f"  inter-cluster correlation: mean={inter.mean():.3f}, max={inter.max():.3f}")
        sizes = pd.Series(labels).value_counts().sort_index()
        p(f"  cluster sizes: {dict(sizes)}")
        p("")

        for r, lab, corr in zip(anomaly_records, labels, intra):
            all_assign_rows.append({"country": country, "province": r["province"],
                                     "n_obs": r["n_obs"], "cluster": int(lab),
                                     "corr_with_centroid": corr})
            status_rows.append({"country": country, "province": r["province"], "status": "clustered"})

    text = "\n".join(lines)
    with open(f"{out_dir}/per_country_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)

    pd.DataFrame(all_assign_rows).to_csv(f"{out_dir}/anomaly_clusters.csv", index=False)

    status_df = pd.DataFrame(status_rows).drop_duplicates(subset=["country", "province"])
    status_df.to_csv(f"{out_dir}/province_status.csv", index=False)
    print(f"\nstatus counts: {dict(status_df['status'].value_counts())}")
    print(f"wrote {out_dir}/per_country_summary.txt, anomaly_clusters.csv, "
          f"province_status.csv, <Country>_k_selection.png")


if __name__ == "__main__":
    main()
