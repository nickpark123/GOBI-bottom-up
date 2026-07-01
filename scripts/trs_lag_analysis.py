"""
TRS lag analysis: for each province, try all combinations of TMEAN and RAINFALL
lags (1-3 months each), run the bottom-up pipeline, and report the best TRS
weighted score across all lag/sign combinations.

Output: one summary table per country in figures/trs_lag_summary/
"""
import os
import glob
import tempfile
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference
from segment_utils import best_segment

TS_ROOT         = "Time_series"
K_MIN           = 120
TYPE_SELF       = -1
MAX_D           = 2
MIN_TOTAL_CASES = 50
MIN_MONTHS      = 24
TEMP_LAGS       = [0, 1, 2, 3]
RAIN_LAGS       = [0, 1, 2, 3]
SIGN_LABELS     = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]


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
    # Drop rows with NaN introduced by the shift
    df = df.iloc[max(tmean_lag, rain_lag):].reset_index(drop=True)
    return df


def run_one_lag(pipeline_df, tmpdir):
    """Run full pipeline on a lagged df inside an existing tmpdir, return (trs_scores, trs_threshold)."""
    tmp_csv      = os.path.join(tmpdir, "prov.csv")
    pipeline_df.to_csv(tmp_csv, index=False)
    interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
    options_file = run_options(interp_file, TYPE_SELF, max_D=MAX_D, out_dir=tmpdir)
    inf_dir      = os.path.join(tmpdir, "inf")
    results_file = run_inference(options_file, D=2, out_dir=inf_dir,
                                 plot=False, k_min=K_MIN)
    opts          = np.load(options_file, allow_pickle=True)
    trs_threshold = max(0.0, float(opts["thres_TRS"]))
    res           = np.load(results_file, allow_pickle=True)
    S_list        = res["S_total_list"].copy()
    var_names     = res["var_names"].tolist()
    pairs         = res["pairs"].tolist()

    cases_col = var_names.index("y4_CASES")
    drivers   = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == drivers)

    M      = S_list[pair_idx, 0, :].shape[0]
    k_vals = np.arange(K_MIN, K_MIN + M, dtype=float)
    trs_scores = [float(np.dot(k_vals, S_list[pair_idx, s, :]) / k_vals.sum())
                  for s in range(4)]

    return trs_scores, trs_threshold


def run_province_trs(args):
    csv_path, region, country, province = args

    base_df = get_province_df(csv_path, province)

    best_trs    = -np.inf
    best_tlag   = None
    best_rlag   = None
    best_sign   = None
    best_thresh = None

    with tempfile.TemporaryDirectory() as tmpdir:
        for tlag in TEMP_LAGS:
            for rlag in RAIN_LAGS:
                lag_dir = os.path.join(tmpdir, f"t{tlag}_r{rlag}")
                os.makedirs(lag_dir, exist_ok=True)
                try:
                    lagged_df              = apply_lag(base_df, tlag, rlag)
                    trs_scores, trs_threshold = run_one_lag(lagged_df, lag_dir)
                    for s, trs in enumerate(trs_scores):
                        if trs > best_trs:
                            best_trs    = trs
                            best_tlag   = tlag
                            best_rlag   = rlag
                            best_sign   = SIGN_LABELS[s]
                            best_thresh = trs_threshold
                except Exception as e:
                    print(f"    lag ({tlag},{rlag}) failed for {province}: {e}")

    return {
        "country":       country,
        "region":        region,
        "province":      province,
        "best_trs":      best_trs,
        "best_tlag":     best_tlag,
        "best_rlag":     best_rlag,
        "best_sign":     best_sign,
        "trs_threshold": best_thresh,
    }


def run_province_trs_safe(args):
    csv_path, region, country, province = args
    try:
        r = run_province_trs(args)
        print(f"  done  {country}/{province}  "
              f"trs={r['best_trs']:.3f}  lag=({r['best_tlag']},{r['best_rlag']})  "
              f"sign={r['best_sign']}")
        return r
    except Exception as e:
        print(f"  fail  {country}/{province}: {e}")
        return None


def make_trs_lag_tables(results):
    os.makedirs("figures/trs_lag_summary", exist_ok=True)
    by_country = {}
    for r in results:
        key = (r["region"], r["country"])
        by_country.setdefault(key, []).append(r)

    for (region, country), prov_results in sorted(by_country.items()):
        prov_results = sorted(prov_results, key=lambda r: r["province"])
        n_rows   = len(prov_results)
        fig_h    = 0.80 + n_rows * 0.30
        fig, ax  = plt.subplots(figsize=(10, fig_h))
        ax.set_position([0, 0, 1, 1])
        ax.axis("off")

        col_labels = ["Province", "Best TRS", "T-lag", "R-lag", "Sign"]
        table_data = [
            [r["province"].title(),
             f"{r['best_trs']:.4f}",
             f"{r['best_tlag']}mo",
             f"{r['best_rlag']}mo",
             r["best_sign"]]
            for r in prov_results
        ]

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

        for i, r in enumerate(prov_results):
            passes = (r["trs_threshold"] is not None and
                      r["best_trs"] > r["trs_threshold"])
            tbl[i + 1, 1].set_facecolor("#aec6cf" if passes else "white")

        title = (f"{country.replace('_', ' ').title()}\n"
                 f"(Temp, Rain) -> Dengue: Best TRS Score by Province (lags 0-3 months)")
        ax.set_title(title, fontsize=10, pad=4)

        out_path = os.path.join("figures/trs_lag_summary", f"{country}_trs_lag_table.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  table -> {out_path}")


def main():
    tasks = []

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
                continue
            if seg["tmean"].isna().all() or seg["total_prec"].isna().all():
                continue
            tasks.append((csv_path, region, country, prov))

    n_countries = len(set(t[2] for t in tasks))
    n_combos    = len(TEMP_LAGS) * len(RAIN_LAGS)
    print(f"Running {len(tasks)} provinces across {n_countries} countries")
    print(f"{n_combos} lag combinations per province = "
          f"{len(tasks) * n_combos} total pipeline runs\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"Running with {n_workers} parallel workers...\n")

    with mp.Pool(n_workers) as pool:
        all_results = pool.map(run_province_trs_safe, tasks)

    results = [r for r in all_results if r is not None]
    print(f"\n{len(results)}/{len(tasks)} provinces succeeded")

    if results:
        passing = sum(1 for r in results
                      if r["trs_threshold"] is not None
                      and r["best_trs"] > r["trs_threshold"])
        print(f"Provinces passing TRS threshold: "
              f"{passing}/{len(results)} ({passing/len(results):.1%})")
        print("\nGenerating tables...")
        make_trs_lag_tables(results)

    print("Done.")


if __name__ == "__main__":
    main()
