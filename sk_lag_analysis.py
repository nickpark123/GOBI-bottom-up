"""
Final S(k) lag analysis: for each province, try all 16 combinations of TMEAN
and RAINFALL lags (0-3 months each), run the bottom-up pipeline, and report
the best final RDS score across all lag/sign combinations.

Output: one summary table per country in figures/sk_lag_summary/
"""
import os
import glob
import tempfile
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import csv as _csv

from interpolation_module import run as run_interpolation
from segment_utils import best_segment, skip_reason
from options import run as run_options
from general_inference import run_inference

TS_ROOT         = "Time_series"
K_MIN           = 120
TYPE_SELF       = -1
MAX_D           = 2
MIN_TOTAL_CASES = 50
MIN_MONTHS      = 24
TEMP_LAGS       = [0, 1, 2, 3]
RAIN_LAGS       = [0, 1, 2, 3]
SIGN_LABELS     = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
SK_THRESHOLD    = 0.85


def get_province_df(csv_path, province):
    df  = pd.read_csv(csv_path)
    raw = df[df["province"] == province].copy()
    p   = best_segment(raw)
    if p is None:
        raise ValueError(f"No qualifying segment for {province}")

    p["y1_TMEAN"]    = p["tmean"]      - 273.15
    p["y2_RAINFALL"] = p["total_prec"] * 1000.0
    p["y4_CASES"]    = p["total_cases"]

    p["_date"] = pd.to_datetime({"year": p["year"], "month": p["month"], "day": 1})
    full_idx   = pd.date_range(p["_date"].min(), p["_date"].max(), freq="MS")
    p = (p.set_index("_date")
          .reindex(full_idx)[["y1_TMEAN", "y2_RAINFALL", "y4_CASES"]]
          .interpolate()
          .reset_index(drop=True))

    return p


def apply_lag(df, tmean_lag, rain_lag):
    df = df.copy()
    if tmean_lag > 0:
        df["y1_TMEAN"] = df["y1_TMEAN"].shift(tmean_lag)
    if rain_lag > 0:
        df["y2_RAINFALL"] = df["y2_RAINFALL"].shift(rain_lag)
    df = df.iloc[max(tmean_lag, rain_lag):].reset_index(drop=True)
    return df


def run_one_lag(pipeline_df, tmpdir):
    """Run full pipeline on a lagged df inside an existing tmpdir, return (sk_scores, s_threshold)."""
    tmp_csv      = os.path.join(tmpdir, "prov.csv")
    pipeline_df.to_csv(tmp_csv, index=False)
    interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
    options_file = run_options(interp_file, TYPE_SELF, max_D=MAX_D, out_dir=tmpdir)
    inf_dir      = os.path.join(tmpdir, "inf")
    results_file = run_inference(options_file, D=2, out_dir=inf_dir,
                                 plot=False, k_min=K_MIN)
    opts        = np.load(options_file, allow_pickle=True)
    s_threshold = float(opts["thres_S"])
    res         = np.load(results_file, allow_pickle=True)
    S_list      = res["S_total_list"].copy()
    var_names   = res["var_names"].tolist()
    pairs       = res["pairs"].tolist()

    cases_col = var_names.index("y4_CASES")
    drivers   = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == drivers)

    sk_scores = [float(S_list[pair_idx, s, -1]) for s in range(4)]

    return sk_scores, s_threshold


def run_province_sk(args):
    csv_path, region, country, province = args

    base_df = get_province_df(csv_path, province)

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
                    lagged_df              = apply_lag(base_df, tlag, rlag)
                    sk_scores, s_threshold = run_one_lag(lagged_df, lag_dir)
                    for s, sk in enumerate(sk_scores):
                        if sk > best_sk:
                            best_sk     = sk
                            best_tlag   = tlag
                            best_rlag   = rlag
                            best_sign   = SIGN_LABELS[s]
                            best_thresh = s_threshold
                        if sk > SK_THRESHOLD:
                            all_passing.append({
                                "sk": sk, "tlag": tlag, "rlag": rlag,
                                "sign": SIGN_LABELS[s], "threshold": s_threshold,
                                "passes": True,
                            })
                except Exception as e:
                    print(f"    lag ({tlag},{rlag}) failed for {province}: {e}")

    # Sort passing combos by sk descending
    all_passing.sort(key=lambda x: x["sk"], reverse=True)

    return {
        "country":      country,
        "region":       region,
        "province":     province,
        "best_sk":      best_sk,
        "best_tlag":    best_tlag,
        "best_rlag":    best_rlag,
        "best_sign":    best_sign,
        "s_threshold":  best_thresh,
        "all_passing":  all_passing,
    }


def run_province_sk_safe(args):
    csv_path, region, country, province = args
    try:
        r = run_province_sk(args)
        print(f"  done  {country}/{province}  "
              f"sk={r['best_sk']:.3f}  lag=({r['best_tlag']},{r['best_rlag']})  "
              f"sign={r['best_sign']}")
        return r
    except Exception as e:
        print(f"  fail  {country}/{province}: {e}")
        return None


def make_sk_lag_tables(results, out_dir="figures/sk_lag_summary", sort_key=None):
    os.makedirs(out_dir, exist_ok=True)
    by_country = {}
    for r in results:
        key = (r["region"], r["country"])
        by_country.setdefault(key, []).append(r)

    for (region, country), prov_results in sorted(by_country.items()):
        prov_results = sorted(prov_results, key=sort_key or (lambda r: r["province"]))

        col_labels = ["Province", "S(k)", "T-lag", "R-lag", "Sign"]

        # Expand provinces with multiple passing combos into multiple rows
        table_data  = []
        highlight   = []  # row indices (0-based, excluding header) to highlight
        for r in prov_results:
            combos = r["all_passing"] if r["all_passing"] else [
                {"sk": r["best_sk"], "tlag": r["best_tlag"],
                 "rlag": r["best_rlag"], "sign": r["best_sign"]}
            ]
            for i, c in enumerate(combos):
                prov_label = r["province"].title() if i == 0 else ""
                table_data.append([prov_label, f"{c['sk']:.4f}",
                                   f"{c['tlag']}mo", f"{c['rlag']}mo", c["sign"]])
                highlight.append(bool(r["all_passing"]))  # True = passing

        n_rows = len(table_data)
        fig_h  = 0.80 + n_rows * 0.30
        fig, ax = plt.subplots(figsize=(10, fig_h))
        ax.set_position([0, 0, 1, 1])
        ax.axis("off")

        title_frac = min(0.12, 1.2 / fig_h)
        tbl = ax.table(cellText=table_data, colLabels=col_labels,
                       cellLoc="center", bbox=[0, 0, 1, 1 - title_frac])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8)
        tbl.auto_set_column_width(list(range(len(col_labels))))

        cell_h = (1 - title_frac) / (n_rows + 1)
        for cell in tbl.get_celld().values():
            cell.set_height(cell_h)

        for j in range(len(col_labels)):
            tbl[0, j].set_facecolor("#2c7bb6")
            tbl[0, j].set_text_props(color="white", fontweight="bold")

        for i, passes in enumerate(highlight):
            tbl[i + 1, 1].set_facecolor("#aec6cf" if passes else "white")

        title = (f"{country.replace('_', ' ').title()}\n"
                 f"(Temp, Rain) -> Dengue: Best Final S(k) by Province (lags 0-3 months)")
        ax.set_title(title, fontsize=10, pad=4)

        out_path = os.path.join(out_dir, f"{country}_sk_lag_table.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  table -> {out_path}")


def print_patterns(results, meta):
    rows = []
    for r in results:
        m = meta.get((r["country"], r["province"]), {})
        rows.append({
            "region":      r["region"],
            "country":     r["country"],
            "province":    r["province"],
            "best_sk":     r["best_sk"],
            "best_tlag":   r["best_tlag"],
            "best_rlag":   r["best_rlag"],
            "best_sign":   r["best_sign"],
            "s_threshold": r["s_threshold"],
            "passes":      r["best_sk"] > SK_THRESHOLD,
            "n_months":    m.get("n_months", np.nan),
            "total_cases": m.get("total_cases", np.nan),
            "start_yr":    m.get("start_yr", np.nan),
        })
    df = pd.DataFrame(rows)
    n  = len(df)

    sep = "-" * 60

    print(f"\n{sep}")
    print("PATTERN ANALYSIS")
    print(sep)

    # By region
    print("\n--- Pass rate by region ---")
    for grp, sub in df.groupby("region"):
        p = sub["passes"].sum(); total = len(sub)
        print(f"  {grp:<30} {p:>3}/{total:<4} ({p/total:.0%})")

    # By data length
    print("\n--- Pass rate by data length ---")
    bins   = [0, 60, 120, 180, 240, 9999]
    labels = ["<5yr", "5-10yr", "10-15yr", "15-20yr", ">20yr"]
    df["yr_bin"] = pd.cut(df["n_months"], bins=bins, labels=labels)
    for grp, sub in df.groupby("yr_bin", observed=True):
        p = sub["passes"].sum(); total = len(sub)
        print(f"  {str(grp):<12} {p:>3}/{total:<4} ({p/total:.0%})")

    # By case burden
    print("\n--- Pass rate by total cases ---")
    cbins   = [0, 500, 5000, 50000, 500000, 1e9]
    clabels = ["<500", "500-5k", "5k-50k", "50k-500k", ">500k"]
    df["case_bin"] = pd.cut(df["total_cases"], bins=cbins, labels=clabels)
    for grp, sub in df.groupby("case_bin", observed=True):
        p = sub["passes"].sum(); total = len(sub)
        print(f"  {str(grp):<15} {p:>3}/{total:<4} ({p/total:.0%})")

    # Best lag distribution (passing only)
    passing = df[df["passes"]]
    print(f"\n--- Best lag distribution (passing provinces, n={len(passing)}) ---")
    print("  T-lag:")
    for lag, cnt in passing["best_tlag"].value_counts().sort_index().items():
        print(f"    {lag}mo: {cnt} ({cnt/len(passing):.0%})")
    print("  R-lag:")
    for lag, cnt in passing["best_rlag"].value_counts().sort_index().items():
        print(f"    {lag}mo: {cnt} ({cnt/len(passing):.0%})")

    # Lag distribution failing provinces
    failing = df[~df["passes"]]
    print(f"\n--- Best lag distribution (failing provinces, n={len(failing)}) ---")
    print("  T-lag:")
    for lag, cnt in failing["best_tlag"].value_counts().sort_index().items():
        print(f"    {lag}mo: {cnt} ({cnt/len(failing):.0%})")
    print("  R-lag:")
    for lag, cnt in failing["best_rlag"].value_counts().sort_index().items():
        print(f"    {lag}mo: {cnt} ({cnt/len(failing):.0%})")

    # Best sign
    print("\n--- Best sign by pass/fail ---")
    print("  Passing:")
    for sign, cnt in passing["best_sign"].value_counts().items():
        print(f"    {sign}: {cnt} ({cnt/len(passing):.0%})")
    print("  Failing:")
    for sign, cnt in failing["best_sign"].value_counts().items():
        print(f"    {sign}: {cnt} ({cnt/len(failing):.0%})")

    # Countries where all provinces fail
    by_country = df.groupby("country")["passes"].agg(["sum", "count"])
    all_fail   = by_country[by_country["sum"] == 0]["count"].sort_values(ascending=False)
    print(f"\n--- Countries where ALL provinces fail ({len(all_fail)}) ---")
    for country, cnt in all_fail.items():
        print(f"  {country:<35} ({cnt} provinces)")

    print(sep)


def main():
    tasks    = []
    meta     = {}
    filtered = []  # (country, province, reason)

    for csv_path in sorted(glob.glob(f"{TS_ROOT}/*/*/data.csv")):
        if "zz " in csv_path or "(excluded)" in csv_path:
            continue
        parts   = csv_path.replace("\\", "/").split("/")
        region  = parts[-3]
        country = parts[-2]
        df      = pd.read_csv(csv_path, usecols=["province", "year", "month",
                                                  "total_cases", "tmean", "total_prec"])
        for prov, grp in df.groupby("province"):
            seg = best_segment(grp)
            if seg is None:
                filtered.append((country, prov, skip_reason(grp)))
                continue
            if seg["tmean"].isna().all() or seg["total_prec"].isna().all():
                filtered.append((country, prov, "climate missing in best segment"))
                continue
            meta[(country, prov)] = {
                "start_yr":    int(seg["year"].min()),
                "end_yr":      int(seg["year"].max()),
                "n_months":    len(seg),
                "total_cases": int(seg["total_cases"].sum()),
            }
            tasks.append((csv_path, region, country, prov))

    # Write filtered log
    os.makedirs("figures", exist_ok=True)
    log_path = "figures/sk_lag_filtered.txt"
    with open(log_path, "w") as f:
        f.write(f"Filtered provinces ({len(filtered)} total)\n\n")
        for country, prov, reason in sorted(filtered):
            f.write(f"{country} / {prov}: {reason}\n")
    print(f"Skipped {len(filtered)} provinces -> {log_path}\n")

    n_countries = len(set(t[2] for t in tasks))
    n_combos    = len(TEMP_LAGS) * len(RAIN_LAGS)
    print(f"Running {len(tasks)} provinces across {n_countries} countries")
    print(f"{n_combos} lag combinations per province = "
          f"{len(tasks) * n_combos} total pipeline runs\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"Running with {n_workers} parallel workers...\n")

    with mp.Pool(n_workers) as pool:
        all_results = pool.map(run_province_sk_safe, tasks)

    results = [r for r in all_results if r is not None]
    print(f"\n{len(results)}/{len(tasks)} provinces succeeded")

    if results:
        passing = sum(1 for r in results if r["best_sk"] > SK_THRESHOLD)
        print(f"Provinces passing S(k) > {SK_THRESHOLD}: "
              f"{passing}/{len(results)} ({passing/len(results):.1%})")

        os.makedirs("figures", exist_ok=True)

        # Save main results CSV
        csv_out = "figures/sk_lag_results.csv"
        with open(csv_out, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["region", "country", "province",
                        "best_sk", "best_tlag", "best_rlag", "best_sign",
                        "s_threshold", "passes",
                        "start_yr", "end_yr", "n_months", "total_cases"])
            for r in results:
                m      = meta.get((r["country"], r["province"]), {})
                passes = r["best_sk"] > SK_THRESHOLD
                w.writerow([r["region"], r["country"], r["province"],
                            r["best_sk"], r["best_tlag"], r["best_rlag"],
                            r["best_sign"], r["s_threshold"], passes,
                            m.get("start_yr"), m.get("end_yr"),
                            m.get("n_months"), m.get("total_cases")])
        print(f"Results saved -> {csv_out}")

        # Save all-passing combos CSV (every sign/lag combo with sk > SK_THRESHOLD)
        csv_all = "figures/sk_lag_all_passing.csv"
        with open(csv_all, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["region", "country", "province",
                        "sk", "tlag", "rlag", "sign", "s_threshold",
                        "start_yr", "end_yr", "n_months", "total_cases"])
            for r in results:
                m = meta.get((r["country"], r["province"]), {})
                for c in r["all_passing"]:
                    w.writerow([r["region"], r["country"], r["province"],
                                c["sk"], c["tlag"], c["rlag"], c["sign"],
                                c["threshold"],
                                m.get("start_yr"), m.get("end_yr"),
                                m.get("n_months"), m.get("total_cases")])
        print(f"All-passing combos saved -> {csv_all}")

        print_patterns(results, meta)
        print("\nGenerating tables...")
        make_sk_lag_tables(results)

    print("Done.")


if __name__ == "__main__":
    main()
