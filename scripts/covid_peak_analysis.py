"""
Runs the full 16-lag S(k) analysis for Bangladesh and Paraguay with the
COVID-era spike removed, and saves summary tables to figures/sk_lag_nopeak/.

Compare against figures/sk_lag_summary/ (tables with spike still present).

  Bangladesh: exclude 2019-07 to 2019-12
  Paraguay:   exclude 2020-01 to 2020-03
"""
import os
import tempfile
import numpy as np
import pandas as pd

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference
from segment_utils import best_segment
from sk_lag_analysis import (apply_lag, run_one_lag, make_sk_lag_tables,
                              TEMP_LAGS, RAIN_LAGS, SIGN_LABELS)

OUT_DIR = "figures/sk_lag_nopeak"

COUNTRIES = [
    # (country, region, province, excl_start, excl_end)
    ("BANGLADESH", "South Asia",    "BANGLADESH", (2019, 7),  (2019, 12)),
    ("PARAGUAY",   "South America", "PARAGUAY",   (2020, 1),  (2020,  3)),
]


def build_base_df(csv_path, province, excl_start, excl_end):
    raw = pd.read_csv(csv_path)
    raw = raw[raw["province"] == province].copy()

    seg = best_segment(raw)
    if seg is None:
        raise ValueError(f"No qualifying segment for {province}")

    # Drop peak months
    ym    = seg["year"] * 12 + seg["month"]
    ym_lo = excl_start[0] * 12 + excl_start[1]
    ym_hi = excl_end[0]   * 12 + excl_end[1]
    seg   = seg[~ym.between(ym_lo, ym_hi)].reset_index(drop=True)

    seg["y1_TMEAN"]    = seg["tmean"]      - 273.15
    seg["y2_RAINFALL"] = seg["total_prec"] * 1000.0
    seg["y4_CASES"]    = seg["total_cases"]

    seg["_date"] = pd.to_datetime({"year": seg["year"], "month": seg["month"], "day": 1})
    full_idx     = pd.date_range(seg["_date"].min(), seg["_date"].max(), freq="MS")
    seg = (seg.set_index("_date")
              .reindex(full_idx)[["y1_TMEAN", "y2_RAINFALL", "y4_CASES"]]
              .interpolate()
              .reset_index(drop=True))
    return seg


def run_province_sk(base_df, region, country):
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
                        if s_threshold is not None and sk > s_threshold:
                            all_passing.append({
                                "sk": sk, "tlag": tlag, "rlag": rlag,
                                "sign": SIGN_LABELS[s], "threshold": s_threshold,
                            })
                except Exception as e:
                    print(f"    lag ({tlag},{rlag}) failed: {e}")

    all_passing.sort(key=lambda x: x["sk"], reverse=True)
    return {
        "country":     country,
        "region":      region,
        "province":    country,
        "best_sk":     best_sk,
        "best_tlag":   best_tlag,
        "best_rlag":   best_rlag,
        "best_sign":   best_sign,
        "s_threshold": best_thresh,
        "all_passing": all_passing,
    }


def main():
    results = []

    for country, region, province, excl_start, excl_end in COUNTRIES:
        csv_path = f"Time_series/{region}/{country}/data.csv"
        print(f"\n{country}: excluding "
              f"{excl_start[0]}-{excl_start[1]:02d} to {excl_end[0]}-{excl_end[1]:02d}")

        base_df = build_base_df(csv_path, province, excl_start, excl_end)
        r = run_province_sk(base_df, region, country)
        results.append(r)

        passing = len(r["all_passing"])
        print(f"  best S(k)={r['best_sk']:.4f}  "
              f"lag=({r['best_tlag']},{r['best_rlag']})  "
              f"sign={r['best_sign']}  "
              f"passing combos={passing}")

    print(f"\nGenerating tables -> {OUT_DIR}/")
    make_sk_lag_tables(results, out_dir=OUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
