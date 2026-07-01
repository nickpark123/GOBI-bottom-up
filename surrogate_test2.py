"""
Windowed surrogate test.

Detects where S(k) rises sharply (z-score on dS), then shuffles TMEAN and
RAINFALL within that window and reruns the full pipeline to build a null
distribution. Tests whether the observed S(k) rise is explainable by chance
alignment of climate variables during that period.

Update TAU_R, TAU_T, SIGN_IDX from run_all_regions_delayed.py results.
"""
import os
import sys
import tempfile
import contextlib
import numpy as np
from joblib import parallel_backend
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference
from delay_utils import apply_raw_delay

# Configuration 
REGION_CSV = "Time_series/timeseries_region_5.csv"
TAU_R      = 0
TAU_T      = 0
SIGN_IDX   = 0     # 0=(+,+), 1=(+,-), 2=(-,+), 3=(-,-)
N_SURR     = 100
Z_THRESH   = 2.0   # z-score threshold for anomaly window detection
BUFFER     = 20    # interpolated steps to pad either side (0.1 month/step → 20 = 2 months)
DROP_COLS  = ["y3_RH"]
K_MIN      = 120
TYPE_SELF  = -1
MAX_D      = 2
START_YEAR = 2014


SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]

def detect_window(S_curve, k_min, z_thresh=2.0, buffer=3):
    """Return (start, end) time-series index covering the full rising episode of S(k)."""
    dS = np.diff(S_curve)
    if dS.std() == 0:
        return None, None
    z = (dS - dS.mean()) / dS.std()

    # anchor on the steepest point
    peak = int(np.argmax(z))
    if z[peak] < z_thresh:
        return None, None

    # walk left/right to capture the full rising episode
    s_start = peak
    while s_start > 0 and dS[s_start - 1] > 0:
        s_start -= 1

    s_end = peak
    while s_end < len(dS) - 1 and dS[s_end + 1] > 0:
        s_end += 1

    s_start = max(0, s_start - buffer)
    s_end   = min(len(S_curve) - 1, s_end + buffer + 1)
    return s_start + k_min, s_end + k_min


def idx_to_date(t_val, offset):
    """Convert t_fit value (in months) to calendar date."""
    m = int(t_val + offset)
    return datetime(START_YEAR + m // 12, m % 12 + 1, 1)


def run_pipeline(df, force_method=None, silent=False):
    """
    Run interpolation → options → inference on df (already delayed).
    Loads all arrays into memory before tmpdir is cleaned up.

    force_method: interpolation method string from a prior real-data call (e.g.
    "fourier_3"). Skips the 16-method selection loop — pass this for all surrogate
    runs after obtaining it from the real-data return value.

    silent: suppress all stdout from sub-modules (use for surrogate runs to avoid
    thousands of interleaved print lines from parallel workers).

    Returns: (S_total_list, thres_S, var_names, pairs, t_fit, best_method)
    """
    # For surrogate runs: force n_jobs=1 inside run_bottomup (which uses Parallel(n_jobs=-1)).
    # The outer mp.Pool already provides combo-level parallelism; letting run_bottomup
    # also spawn 8 threads per call causes 7 workers × 8 threads = 56 threads on 8 cores.
    parallel_ctx = parallel_backend("threading", n_jobs=1) if silent else contextlib.nullcontext()
    stdout_ctx = open(os.devnull, "w") if silent else contextlib.nullcontext()
    with parallel_ctx, stdout_ctx as _devnull:
        if silent:
            sys.stdout = _devnull
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_csv      = os.path.join(tmpdir, "region.csv")
                df.to_csv(tmp_csv, index=False)
                interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir,
                                                 force_method=force_method)
                best_method  = str(np.load(interp_file, allow_pickle=True)["method"])
                options_file = run_options(interp_file, TYPE_SELF, max_D=MAX_D, out_dir=tmpdir)
                results_file = run_inference(options_file, D=2,
                                             out_dir=os.path.join(tmpdir, "inf"),
                                             plot=False, k_min=K_MIN)
                thres_S   = float(np.load(options_file, allow_pickle=True)["thres_S"])
                res       = np.load(results_file, allow_pickle=True)
                S_list    = res["S_total_list"].copy()
                t_fit     = res["t_fit"].copy()
                var_names = res["var_names"].tolist()
                pairs     = res["pairs"].tolist()
        finally:
            if silent:
                sys.stdout = sys.__stdout__
    return S_list, thres_S, var_names, pairs, t_fit, best_method


# ==============================
# Permutation surrogate test (for all_regions_delays.py)
# ==============================

def run_permutation(delayed_df, pair_idx, sign_idx, n_surr=100,
                    real_pct=None, thres_S=None, verbose=True):
    """
    Full-permutation surrogate test on a pre-delayed DataFrame.
    Shuffles RAINFALL and TMEAN independently (one at a time) matching the
    original paper's approach. thres_S is fixed from the real run throughout.

    Pass real_pct and thres_S from the caller to avoid an extra pipeline run and
    ensure reference values are identical to those used in delay selection.
    If omitted, they are computed from a fresh pipeline run on delayed_df.

    Returns: (p_rain, p_tmean)
    Caller combines these via Fisher's method: -2*(log(p_rain)+log(p_tmean)) ~ chi2(df=4).
    """
    if thres_S is None or real_pct is None:
        S_real, thres_S, _, _, _, _ = run_pipeline(delayed_df)
        real_pct = float(np.mean(S_real[pair_idx, sign_idx, :] > thres_S))
    if verbose:
        print(f"    real pct_above = {real_pct:.3f}  (thres_S = {thres_S:.3f})")

    null_rain  = np.zeros(n_surr)
    null_tmean = np.zeros(n_surr)

    for i in range(n_surr):
        surr = delayed_df.copy()
        surr["y2_RAINFALL"] = np.random.permutation(surr["y2_RAINFALL"].values)
        S, _, _, _, _, _ = run_pipeline(surr)
        null_rain[i] = float(np.mean(S[pair_idx, sign_idx, :] > thres_S))

        surr = delayed_df.copy()
        surr["y1_TMEAN"] = np.random.permutation(surr["y1_TMEAN"].values)
        S, _, _, _, _, _ = run_pipeline(surr)
        null_tmean[i] = float(np.mean(S[pair_idx, sign_idx, :] > thres_S))

        if verbose and (i + 1) % 10 == 0:
            print(f"    {i+1}/{n_surr}  "
                  f"rain null={null_rain[:i+1].mean():.3f}  "
                  f"tmean null={null_tmean[:i+1].mean():.3f}")

    p_rain  = float(np.mean(null_rain  >= real_pct))
    p_tmean = float(np.mean(null_tmean >= real_pct))
    return p_rain, p_tmean


# ==============================
# Windowed sign-flip surrogate test (callable API)
# ==============================

def run(region_csv, tau_r=0, tau_t=0, sign_idx=0, n_surr=100,
        z_thresh=2.0, buffer=20, out_dir="figures"):

    region = os.path.basename(region_csv).replace(".csv", "").replace("timeseries_", "")
    offset = max(tau_r, tau_t)
    print(f"\nSurrogate test — {region}  τR={tau_r} τT={tau_t}  sign={SIGN_LABELS[sign_idx]}")

    df      = pd.read_csv(region_csv).drop(columns=DROP_COLS)
    delayed = apply_raw_delay(df, tau_r, tau_t)

    # ── Real inference ──
    print("Running real inference...")
    S_real, thres_S, var_names, pairs, t_fit, _ = run_pipeline(delayed)

    cases_col = var_names.index("y4_CASES")
    drivers   = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == drivers)

    # ── Detect window from S(k) rise ──
    win_s, win_e = detect_window(S_real[pair_idx, sign_idx, :], K_MIN, z_thresh, buffer)
    if win_s is None:
        print(f"No S(k) rise detected at z ≥ {z_thresh}. Exiting.")
        return None

    # Convert interpolated indices → monthly indices for DataFrame shuffling
    win_s_m = int(t_fit[win_s])
    win_e_m = int(t_fit[min(win_e, len(t_fit) - 1)]) + 1

    d_start = idx_to_date(t_fit[win_s], offset)
    d_end   = idx_to_date(t_fit[min(win_e - 1, len(t_fit) - 1)], offset)
    print(f"S(k) rise window: interp indices {win_s}–{win_e}  →  monthly rows {win_s_m}–{win_e_m}  "
          f"({d_start:%Y-%m} to {d_end:%Y-%m})\n")

    real_S = float(S_real[pair_idx, sign_idx, win_e - K_MIN]
                   - S_real[pair_idx, sign_idx, win_s - K_MIN])
    print(f"Real ΔS within window = {real_S:.3f}\n")

    # ── Surrogate runs ──
    print(f"Running {n_surr} surrogate runs...")
    num_steps    = S_real.shape[2]
    null_S       = np.zeros(n_surr)
    null_S_curves = np.zeros((n_surr, num_steps))

    for i in range(n_surr):
        rain  = delayed["y2_RAINFALL"].values.copy()
        tmean = delayed["y1_TMEAN"].values.copy()
        rain[win_s_m:win_e_m]  = np.random.permutation(rain[win_s_m:win_e_m])
        tmean[win_s_m:win_e_m] = np.random.permutation(tmean[win_s_m:win_e_m])
        # sign_flip alternative: preserves magnitudes, randomizes direction
        # n = win_e_m - win_s_m
        # mean = rain[win_s_m:win_e_m].mean(); rain[win_s_m:win_e_m] = mean + np.random.choice([-1,1], n) * np.abs(rain[win_s_m:win_e_m] - mean)
        # mean = tmean[win_s_m:win_e_m].mean(); tmean[win_s_m:win_e_m] = mean + np.random.choice([-1,1], n) * np.abs(tmean[win_s_m:win_e_m] - mean)

        surr = delayed.copy()
        surr["y2_RAINFALL"] = rain
        surr["y1_TMEAN"]    = tmean

        S_surr, _, _, _, _, _ = run_pipeline(surr)
        null_S_curves[i]   = S_surr[pair_idx, sign_idx, :]
        null_S[i]          = float(S_surr[pair_idx, sign_idx, win_e - K_MIN]
                                   - S_surr[pair_idx, sign_idx, win_s - K_MIN])

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n_surr}  (null mean so far = {null_S[:i+1].mean():.3f})")

    p_value = float(np.mean(null_S >= real_S))
    print(f"\np-value = {p_value:.3f}  "
          f"({int(np.sum(null_S >= real_S))}/{n_surr} surrogates ≥ real)")

    os.makedirs(out_dir, exist_ok=True)
    t_axis      = t_fit[K_MIN:]
    real_curve  = S_real[pair_idx, sign_idx, :]
    win_s_date  = d_start
    win_e_date  = d_end

    # ── Viz 1: S(k) with shaded window ──
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t_axis, real_curve, color="steelblue", linewidth=2, label=f"S(k) {SIGN_LABELS[sign_idx]}")
    ax.axhline(thres_S, color="black", linewidth=1, linestyle="--", label=f"threshold={thres_S:.2f}")
    ax.axvspan(t_axis[win_s - K_MIN], t_axis[min(win_e - K_MIN, len(t_axis) - 1)],
               alpha=0.2, color="orange", label=f"detected window\n({win_s_date:%Y-%m} – {win_e_date:%Y-%m})")
    ax.set_xlabel("Time")
    ax.set_ylabel("S (cumulative)")
    ax.set_title(f"{region}: S(k) with detected rise window  (p = {p_value:.3f})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    out1 = os.path.join(out_dir, f"surrogate_{region}_window.png")
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out1}")

    # ── Viz 3: real S(k) vs surrogate curves ──
    fig, ax = plt.subplots(figsize=(12, 4))
    for i in range(n_surr):
        ax.plot(t_axis, null_S_curves[i], color="gray", linewidth=0.5, alpha=0.4)
    ax.plot(t_axis, real_curve, color="red", linewidth=2.5, label=f"Real S(k)  {SIGN_LABELS[sign_idx]}", zorder=5)
    ax.axhline(thres_S, color="black", linewidth=1, linestyle="--", label=f"threshold={thres_S:.2f}")
    ax.axvspan(t_axis[win_s - K_MIN], t_axis[min(win_e - K_MIN, len(t_axis) - 1)],
               alpha=0.15, color="orange", label="shuffled window")
    ax.set_xlabel("Time")
    ax.set_ylabel("S (cumulative)")
    ax.set_title(f"{region}: Real vs {n_surr} surrogate S(k) curves  (p = {p_value:.3f})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    out3 = os.path.join(out_dir, f"surrogate_{region}_curves.png")
    fig.savefig(out3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out3}")

    # ── Viz: null distribution (KDE) ──
    from scipy.stats import gaussian_kde
    fig, ax = plt.subplots(figsize=(6, 4))
    kde = gaussian_kde(null_S, bw_method=0.3)
    xs  = np.linspace(null_S.min() - 0.1, null_S.max() + 0.1, 300)
    ax.fill_between(xs, kde(xs), alpha=0.4, color="steelblue")
    ax.plot(xs, kde(xs), color="steelblue", linewidth=2, label=f"Null ΔS  (N={n_surr})")
    ax.axvline(real_S, color="red", linewidth=2,
               label=f"Real ΔS = {real_S:.3f}")
    ax.set_xlabel("ΔS within rise window")
    ax.set_ylabel("Density")
    ax.set_title(f"{region}: Surrogate null distribution  (p = {p_value:.3f})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    out_hist = os.path.join(out_dir, f"surrogate_{region}_histogram.png")
    fig.savefig(out_hist, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_hist}")

    return {"region": region, "p_value": p_value, "real_S": real_S,
            "null_S": null_S, "window": (d_start, d_end)}


# ==============================
#  entry point
# ==============================

def main():
    run(REGION_CSV, TAU_R, TAU_T, SIGN_IDX, N_SURR, Z_THRESH, BUFFER)


if __name__ == "__main__":
    main()
