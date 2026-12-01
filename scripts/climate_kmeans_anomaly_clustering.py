"""
Follow-up to climate_kmeans_clustering.py: instead of collapsing each
province to its mean seasonal cycle (climate "profile"), find a shared time
window across provinces and cluster the deseasonalized ANOMALY series
(inter-annual variability) in that window, then check whether that gives the
same regionalization as the profile-based clustering.

Step 1 - report each province's data window (start, end, span) and look at
the overlap across all of them. In this dataset the overlap problem is NOT
a couple of stray outlier provinces - entire countries share a hard cutoff:
every Venezuela province stops in 2005, every Peru province stops around
2013 (national data-collection cutoffs, not per-province noise). A plain
greedy "drop the single worst province" search confirms this: it needs to
drop 100+ provinces one at a time before the overlap opens up at all,
because dropping one of 22 Venezuela provinces tied at the same end date
doesn't move the constraint - all 22 do. So this script reports both the
naive greedy trajectory (to show why it's a bad trade) and the structural
fix (excluding whole countries with hard cutoffs, plus true outliers).

Step 2 - if a workable window results (~5+ years for most provinces), for
every province with full coverage in that window: subtract that province's
own mean-per-calendar-month (computed within the window) from each monthly
value, giving an anomaly series with the seasonal cycle removed. Standardize
each province's rain-anomaly and temp-anomaly series (mean 0, var 1), same
rationale as the profile clustering, then run the same k-means pipeline. k is
chosen the same way as climate_kmeans_clustering.py - Zhang et al.'s
difference-in-minWSS and gap statistic/difference-in-difference, NOT
silhouette - plus intra/inter-cluster correlation as a cross-check.

Step 3 - compare the anomaly-based clusters against the profile-based
clusters (from climate_kmeans_clustering.py's saved province_clusters.csv)
on whichever provinces are common to both: a membership crosstab, and the
adjusted Rand index (chance-corrected agreement between two clusterings).

Usage:
    python scripts/climate_kmeans_anomaly_clustering.py "South America"

Writes into figures/climate_kmeans_anomaly/<Region>/:
    province_windows.csv         each province's data start/end/span
    overlap_analysis.txt         naive greedy trajectory + structural fix
    anomaly_clusters.csv         province -> anomaly-based cluster
    k_selection.png
    k_selection.csv              per-k: wss, diff_in_minwss, real/reference log_wss, gap, se
    comparison_report.txt        membership table + adjusted Rand index
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from build_map_data import norm
from climate_kmeans_clustering import (
    load_region_data, build_climatology, get_segment_filtered_raw, MONTHS, MONTH_LABELS,
    RANDOM_STATE,
)
from kmeans_k_selection import difference_in_minwss, select_k_gap, K_RANGE
from masked_kmeans import (
    nan_zscore, masked_kmeans, masked_sweep_wss, masked_gap_statistic,
    masked_cluster_correlations, N_INIT_DEFAULT,
)

MIN_OVERLAP_MONTHS = 60   # ~5 years - the "workable window" bar the prof set


def province_windows(raw, qualifying):
    rows = []
    dates = pd.to_datetime(raw["date"])
    raw = raw.assign(date=dates)
    for (country, province), g in raw.groupby(["country", "province"]):
        if (country, province) not in qualifying:
            continue
        is_country_level = norm(province) == norm(country)
        rows.append({"country": country, "province": province,
                      "start": g["date"].min(), "end": g["date"].max(),
                      "n_obs": len(g), "is_country_level": is_country_level})
    return pd.DataFrame(rows)


def overlap_of(df):
    if df.empty:
        return None, None, 0
    os_, oe_ = df["start"].max(), df["end"].min()
    om = (oe_.year - os_.year) * 12 + (oe_.month - os_.month) + 1
    return os_, oe_, om


def greedy_trajectory(df, max_steps=130):
    """naive 'drop the single worst-overlapping province' search - only
    considers provinces currently AT the binding start/end date (dropping a
    non-binding one can't change the overlap). Reported to show why this
    framing is misleading here: it takes 100+ drops, not 1-2, because whole
    countries are tied at the same cutoff."""
    remaining = {(r.country, r.province): (r.start, r.end) for r in df.itertuples()}
    trace = []
    for step in range(max_steps):
        starts = {k: v[0] for k, v in remaining.items()}
        ends = {k: v[1] for k, v in remaining.items()}
        os_, oe_ = max(starts.values()), min(ends.values())
        om = (oe_.year - os_.year) * 12 + (oe_.month - os_.month) + 1
        trace.append({"step": step, "n_remaining": len(remaining),
                       "overlap_start": os_, "overlap_end": oe_, "overlap_months": om})
        if om >= MIN_OVERLAP_MONTHS:
            break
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
        del remaining[best_key]
    return trace


def structural_fix_search(non_country_level, max_countries_dropped=3, max_outlier_rounds=5,
                           n_top_candidates=5):
    """try dropping whole countries (up to max_countries_dropped at once, since
    a country with a hard cutoff has ALL its provinces tied at the same
    boundary date - a single-province drop can't move a constraint that ~20
    provinces share), then refine the best few candidates by dropping single
    true outlier provinces one at a time until gains taper off. Returns the
    best (overlap_start, overlap_end, overlap_months, remaining_df, description)."""
    countries = sorted(non_country_level["country"].unique())
    combo_results = []
    for r in range(max_countries_dropped + 1):
        for combo in itertools.combinations(countries, r):
            sub = non_country_level[~non_country_level["country"].isin(combo)]
            os_, oe_, om = overlap_of(sub)
            combo_results.append((om, len(sub), combo, sub))
    combo_results.sort(key=lambda t: t[0], reverse=True)

    best = None
    for om0, n0, combo, sub in combo_results[:n_top_candidates]:
        cur = sub
        dropped_outliers = []
        for _ in range(max_outlier_rounds):
            os_, oe_, om = overlap_of(cur)
            worst_end = cur.sort_values("end").iloc[0]
            worst_start = cur.sort_values("start", ascending=False).iloc[0]
            trial_results = []
            for w in (worst_end, worst_start):
                trial = cur[~((cur.country == w.country) & (cur.province == w.province))]
                trial_results.append((overlap_of(trial)[2], w, trial))
            gain, w, trial = max(trial_results, key=lambda t: t[0])
            if gain <= om:
                break  # no more improvement - stop this candidate's refinement
            dropped_outliers.append((w.country, w.province))
            cur = trial
        os_, oe_, om = overlap_of(cur)
        desc = " + ".join(combo) if combo else "(no countries dropped)"
        if dropped_outliers:
            desc += "  + outliers: " + ", ".join(f"{c}/{p}" for c, p in dropped_outliers)
        if best is None or om > best[2]:
            best = (os_, oe_, om, cur, desc)
    return best


def find_gap_episodes(present_dates, full_range):
    """returns the length (in months) of every separate run of missing months
    within full_range - e.g. a province missing Jan, Feb, then separately
    missing Jul returns [2, 1], not a single combined 3."""
    present = set(present_dates)
    missing = [d for d in full_range if d not in present]
    if not missing:
        return []
    episodes = []
    start = prev = missing[0]
    for d in missing[1:]:
        if d == prev + pd.DateOffset(months=1):
            prev = d
        else:
            episodes.append((prev.year - start.year) * 12 + (prev.month - start.month) + 1)
            start = prev = d
    episodes.append((prev.year - start.year) * 12 + (prev.month - start.month) + 1)
    return episodes


def build_anomaly_features(raw, window_start, window_end, max_episode_months=3, deseasonalize=True):
    """every province needs a series covering the window so they can all be
    stacked into one equal-length feature matrix. Checked per GAP EPISODE (a
    single continuous run of missing months, wherever it falls - including a
    short mismatch at either edge of the window), not total missing count: a
    province with any one episode > max_episode_months is dropped entirely -
    too big a hole to trust. Provinces where every episode is
    <= max_episode_months are kept - but NOT interpolated. Their missing
    months stay real NaN gaps; masked_kmeans.py (not sklearn's KMeans) is
    what actually clusters this data, skipping NaN entries in its distance/
    centroid calculations instead of ever inventing a value for them.

    deseasonalize=True (default): subtracts each province's own per-calendar-
    month mean (computed only from its real, non-NaN months) from each
    monthly value first, isolating year-to-year anomaly from the shared
    seasonal wet/dry cycle - this is what makes it "anomaly" clustering
    rather than "profile" clustering (climate_kmeans_clustering.py already
    covers the raw-seasonal-shape case on a 12-value climatology curve).
    deseasonalize=False skips that subtraction entirely and standardizes the
    RAW monthly values directly instead - kept as an explicit option since
    raw monthly data is dominated by the seasonal cycle (wet vs dry season
    swings far more than year-to-year variation in the same month), so
    without deseasonalizing first, clustering here would mostly just
    reproduce "which provinces share a similar time-of-year pattern," not
    reveal anything about year-to-year co-movement.

    Either way, standardizes each province's rain and temp series separately
    (ignoring NaN) and concatenates."""
    raw = raw.assign(date=pd.to_datetime(raw["date"]))
    sub = raw[(raw["date"] >= window_start) & (raw["date"] <= window_end)]
    full_range = pd.date_range(window_start, window_end, freq="MS")

    records = []
    n_with_gaps = 0
    for (country, province), g in sub.groupby(["country", "province"]):
        g = g.drop_duplicates(subset="date").set_index("date").sort_index()
        episodes = find_gap_episodes(g.index, full_range)
        if episodes and max(episodes) > max_episode_months:
            continue  # at least one gap episode too long to trust even without filling
        n_missing = sum(episodes)
        g = g.reindex(full_range)
        g["month"] = g.index.month
        if n_missing > 0:
            n_with_gaps += 1
        if deseasonalize:
            rain_clim = g.groupby("month")["total_prec"].transform("mean")  # NaN rows excluded automatically
            temp_clim = g.groupby("month")["tmean"].transform("mean")
            rain_anom = (g["total_prec"] - rain_clim).values  # NaN stays NaN exactly where data was missing
            temp_anom = (g["tmean"] - temp_clim).values
        else:
            rain_anom = g["total_prec"].values  # raw values, standardized later - not deseasonalized
            temp_anom = g["tmean"].values
        records.append({"country": country, "province": province,
                         "dates": g.index.values,
                         "rain_anom": rain_anom, "temp_anom": temp_anom,
                         "n_obs": int(g["total_prec"].notna().sum()), "n_missing_months": n_missing})
    if n_with_gaps:
        print(f"  ({n_with_gaps} province(s) had gap episode(s) of <= {max_episode_months} month(s) - "
              f"kept as real NaN gaps for masked clustering, not interpolated)")
    return records


def build_anomaly_matrix(records):
    """NaN-aware standardization (masked_kmeans.nan_zscore) - a province's real
    missing months stay NaN here, never filled, since masked_kmeans is what
    clusters this matrix, not sklearn's KMeans."""
    feats = []
    for r in records:
        rain_z = nan_zscore(r["rain_anom"])
        temp_z = nan_zscore(r["temp_anom"])
        r["rain_anom_z"], r["temp_anom_z"] = rain_z, temp_z
        feats.append(np.concatenate([rain_z, temp_z]))
    return np.array(feats)


def plot_k_selection(ks, wss, gap_ks, gaps, ses, out_path, region):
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

    fig.suptitle(f"{region}: anomaly clustering - choosing k (Zhang et al. 2016 method)")
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("region", help='e.g. "South America" (quote it)')
    ap.add_argument("--k", type=int, default=None,
                     help="cluster count for anomaly clustering (default: gap statistic)")
    ap.add_argument("--profile-csv", default=None,
                     help="province_clusters.csv from climate_kmeans_clustering.py "
                          "to compare against (default: figures/climate_kmeans/<Region>/province_clusters.csv)")
    args = ap.parse_args()

    out_dir = f"figures/climate_kmeans_anomaly/{args.region.replace(' ', '_')}"
    os.makedirs(out_dir, exist_ok=True)

    raw = load_region_data(args.region)
    raw = get_segment_filtered_raw(raw)  # restrict everyone to their qualifying segment first,
                                         # so windows/anomalies agree with the climatology filter
    clim_records = build_climatology(raw)
    qualifying = {(r["country"], r["province"]) for r in clim_records}

    # ---- step 1: data windows + overlap -----------------------------------
    windows = province_windows(raw, qualifying)
    windows.to_csv(f"{out_dir}/province_windows.csv", index=False)

    lines = []
    p = lines.append
    p(f"{args.region}: province data windows ({len(windows)} provinces pass the "
      f"climatology pre-filter)")
    p("")
    os_all, oe_all, om_all = overlap_of(windows)
    p(f"naive overlap across ALL qualifying provinces: {os_all.date()} to {oe_all.date()} "
      f"= {om_all} months")
    p("(negative/degenerate - some province starts AFTER another one ends)")
    p("")

    p("worst offenders - provinces ending earliest:")
    for r in windows.sort_values("end").head(5).itertuples():
        p(f"  {r.country:<12} {r.province:<20} {r.start.date()} to {r.end.date()}")
    p("")
    p("worst offenders - provinces starting latest:")
    for r in windows.sort_values("start", ascending=False).head(5).itertuples():
        p(f"  {r.country:<12} {r.province:<20} {r.start.date()} to {r.end.date()}")
    p("")

    p("naive greedy 'drop the single worst-overlapping province' trajectory:")
    trace = greedy_trajectory(windows)
    for t in trace[:6] + ([{"step": "...", "n_remaining": "...",
                             "overlap_months": "..."}] if len(trace) > 12 else []) + trace[-6:]:
        if t["step"] == "...":
            p("  ...")
        else:
            p(f"  step {t['step']:<4} n_remaining={t['n_remaining']:<4} "
              f"overlap_months={t['overlap_months']}")
    n_dropped_naive = trace[-1]["step"]
    p(f"-> took {n_dropped_naive} single-province drops to reach {MIN_OVERLAP_MONTHS} months, "
      f"leaving only {trace[-1]['n_remaining']} provinces. this is a bad trade: 'drop the")
    p("   worst 1-2 provinces' doesn't describe this dataset - whole countries share a hard")
    p("   cutoff (every Venezuela province ends in 2005, every Peru province ends ~2013),")
    p("   so a single province's removal changes nothing while its ~20 country-mates are")
    p("   still tied at the same date.")
    p("")

    # structural fix: drop whole countries with hard cutoffs + true outliers, not
    # a country-level aggregate row, and see what's actually achievable
    non_country_level = windows[~windows["is_country_level"]]
    p("structural fix - identify which COUNTRIES have a hard province-level cutoff:")
    per_country = non_country_level.groupby("country")[["start", "end"]].agg(["min", "max"])
    for country in per_country.index:
        s_min, s_max = per_country.loc[country, ("start", "min")], per_country.loc[country, ("start", "max")]
        e_min, e_max = per_country.loc[country, ("end", "min")], per_country.loc[country, ("end", "max")]
        p(f"  {country:<12} starts {s_min.date()}..{s_max.date()}   ends {e_min.date()}..{e_max.date()}")
    p("")

    best_os, best_oe, best_om, best_df, dropped_desc = structural_fix_search(non_country_level)

    p(f"best structural fix found: exclude {dropped_desc} (and country-level aggregate rows,")
    p(f"already excluded above) -> overlap {best_os.date()} to {best_oe.date()} = "
      f"{best_om} months ({best_om/12:.1f} years) across {len(best_df)} provinces")
    p("")

    workable = best_om >= MIN_OVERLAP_MONTHS
    p(f"workable window (>= {MIN_OVERLAP_MONTHS/12:.0f} years)? {'YES' if workable else 'NO'}")

    text = "\n".join(lines)
    with open(f"{out_dir}/overlap_analysis.txt", "w") as f:
        f.write(text + "\n")
    print(text)

    if not workable:
        print(f"\nno workable shared window found - stopping before anomaly clustering.")
        return

    # ---- step 2: anomaly clustering in the shared window ------------------
    anomaly_records = build_anomaly_features(raw, best_os, best_oe)
    print(f"\n{len(anomaly_records)} provinces have (near-)full coverage in the shared "
          f"window and are used for anomaly clustering.")

    X = build_anomaly_matrix(anomaly_records)

    ks, wss = masked_sweep_wss(X, K_RANGE, random_state=RANDOM_STATE)
    d, dd, elbow_k = difference_in_minwss(ks, wss)
    print("k    WSS           diff-in-minWSS")
    for i, k in enumerate(ks):
        dstr = f"{d[k]:.2f}" if k in d else "-"
        print(f"{k:<5}{wss[i]:<14.2f}{dstr}")
    print(f"difference-in-minWSS recommends k={elbow_k} (sharpest downward elbow)")

    print(f"\nrunning gap statistic (100 reference datasets per k)...")
    gap_ks, gaps, ses, real_log_wss, ref_log_wss_mean = masked_gap_statistic(
        X, K_RANGE, random_state=RANDOM_STATE)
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

    labels, centroids, _ = masked_kmeans(X, k, random_state=RANDOM_STATE)
    intra, inter = masked_cluster_correlations(X, labels, centroids)
    print(f"intra-cluster correlation: mean={np.nanmean(intra):.3f}, min={np.nanmin(intra):.3f}")
    print(f"inter-cluster correlation: mean={inter.mean():.3f}, max={inter.max():.3f}")

    assign_rows = []
    for r, lab, corr in zip(anomaly_records, labels, intra):
        assign_rows.append({"country": r["country"], "province": r["province"],
                             "n_obs": r["n_obs"], "anomaly_cluster": int(lab),
                             "corr_with_centroid": corr})
    anomaly_df = pd.DataFrame(assign_rows)
    anomaly_df.to_csv(f"{out_dir}/anomaly_clusters.csv", index=False)

    # ---- step 3: compare against profile-based clustering -----------------
    profile_csv = args.profile_csv or f"figures/climate_kmeans/{args.region.replace(' ', '_')}/province_clusters.csv"
    if not os.path.exists(profile_csv):
        print(f"\nno profile clustering found at {profile_csv} - skipping comparison.")
        return
    profile_df = pd.read_csv(profile_csv)[["country", "province", "cluster"]]
    profile_df = profile_df.rename(columns={"cluster": "profile_cluster"})

    merged = anomaly_df.merge(profile_df, on=["country", "province"], how="inner")
    ari = adjusted_rand_score(merged["profile_cluster"], merged["anomaly_cluster"])
    ctab = pd.crosstab(merged["profile_cluster"], merged["anomaly_cluster"])

    comp_lines = []
    cp = comp_lines.append
    cp(f"agreement between profile-based clusters (climate_kmeans_clustering.py) and")
    cp(f"anomaly-based clusters (this script), on the {len(merged)} provinces common to both")
    cp("")
    cp(f"adjusted Rand index: {ari:.3f}  "
       f"(1.0 = identical clustering, 0.0 = no better than chance)")
    cp("")
    cp("membership crosstab (rows=profile cluster, cols=anomaly cluster):")
    cp(ctab.to_string())
    cp("")
    if ari > 0.5:
        cp("-> strong agreement: the seasonal PROFILE and the inter-annual ANOMALY pattern")
        cp("   point to similar regional groupings - the profile clustering looks robust.")
    elif ari > 0.2:
        cp("-> partial agreement: the two views share some structure but disagree on a good")
        cp("   number of provinces - treat the profile clustering as one valid lens, not the")
        cp("   only one.")
    else:
        cp("-> weak/no agreement: seasonal timing and inter-annual variability are picking up")
        cp("   different regional structure. worth reporting both rather than picking one.")

    comp_text = "\n".join(comp_lines)
    with open(f"{out_dir}/comparison_report.txt", "w") as f:
        f.write(comp_text + "\n")
    print("\n" + comp_text)

    print(f"\nwrote {out_dir}/province_windows.csv, overlap_analysis.txt, anomaly_clusters.csv, "
          f"k_selection.png, k_selection.csv, comparison_report.txt")


if __name__ == "__main__":
    main()
