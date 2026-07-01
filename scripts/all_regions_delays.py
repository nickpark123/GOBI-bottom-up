import os
import glob
import tempfile
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from datetime import datetime

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference
from scipy.stats import chi2
from joblib import Parallel, delayed as joblib_delayed
from delay_utils import DELAY_GRID, apply_raw_delay
from surrogate_test2 import run_permutation


def _test_dominant_delay(d_idx, tr, tt, df, pair_idx, sign_idx, real_pct, thres_S, n_surr):
    """Joblib worker: runs surrogate test for one dominant delay and returns p-values."""
    delayed_d = apply_raw_delay(df, tr, tt)
    p_r, p_t  = run_permutation(delayed_d, pair_idx, sign_idx, n_surr=n_surr,
                                 real_pct=real_pct, thres_S=thres_S, verbose=False)
    stat = -2 * (np.log(max(p_r, 1e-12)) + np.log(max(p_t, 1e-12)))
    p_c  = float(1 - chi2.cdf(stat, df=4))
    return d_idx, p_r, p_t, p_c

DROP_COLS   = ["y3_RH"]
START_YEAR  = 2014
K_MIN       = 120
TYPE_SELF   = -1
MAX_D       = 2
SIGN_COMBOS = list(itertools.product([1, -1], repeat=2))

# A result is accepted only if it clears both bars; otherwise classified as uncertain
PCT_THRESH  = 0.50   # minimum fraction of time steps above threshold
# margin > 0 is the second condition (mean S must sit above threshold on average)
N_SURR      = 100    # permutation surrogates per variable (rain + tmean tested separately)


def sign_label(signs):
    return "(" + ",".join("+" if s == 1 else "-" for s in signs) + ")"


def run_region_delayed(csv_path):
    region = os.path.basename(csv_path).replace(".csv", "")
    print(f"\n--- {region} ---")

    df = pd.read_csv(csv_path).drop(columns=DROP_COLS)

    all_S      = []   # S_total_list per delay combo
    all_R      = []   # R_total_list per delay combo
    all_thres  = []   # thres_S per delay combo
    all_t_fit  = []   # t_fit per delay combo

    for tau_R, tau_T in DELAY_GRID:
        print(f"  tR={tau_R} tT={tau_T}", end=" ", flush=True)

        df_delayed = apply_raw_delay(df, tau_R, tau_T)
        infer_dir  = os.path.join("inference_outputs_delayed", region,
                                  f"tR{tau_R}_tT{tau_T}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv      = os.path.join(tmpdir, f"{region}.csv")
            df_delayed.to_csv(tmp_csv, index=False)

            interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
            options_file = run_options(interp_file, TYPE_SELF,
                                       max_D=MAX_D, out_dir=tmpdir)
            results_file = run_inference(options_file, D=2,
                                         out_dir=infer_dir,
                                         plot=False, k_min=K_MIN)
            thres_S = float(np.load(options_file, allow_pickle=True)["thres_S"])

        # results_file lives outside tmpdir — safe to load after context exits
        res = np.load(results_file, allow_pickle=True)
        all_S.append(res["S_total_list"])
        all_R.append(res["R_total_list"])
        all_thres.append(thres_S)
        all_t_fit.append(res["t_fit"])
        print("done")

    # var_names and pairs are structurally identical across all delay combos;
    # reuse from the last loaded res rather than re-reading a hardcoded path
    var_names = res["var_names"].tolist()
    pairs     = res["pairs"].tolist()
    cases_col = var_names.index("y4_CASES")
    drivers   = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == drivers)

    # pct_above[d_idx, s_idx]: fraction of time steps where S(k) > thres_S
    # margin[d_idx, s_idx]:    mean(S(k) - thres_S) — signal strength above threshold
    pct_above   = np.zeros((len(DELAY_GRID), 4))
    margin = np.zeros((len(DELAY_GRID), 4))
    for d_idx, thres in enumerate(all_thres):
        for s_idx in range(4):
            S_curve = all_S[d_idx][pair_idx, s_idx, :]
            pct_above[d_idx, s_idx] = np.mean(S_curve > thres)
            margin[d_idx, s_idx]    = np.mean(S_curve - thres)

    # Dominant sign: whichever sign type has the most delays at the global max pct_above
    max_pct      = pct_above.max()
    count_at_max = np.array([int(np.sum(pct_above[:, s] == max_pct)) for s in range(4)])
    best_s       = int(np.argmax(count_at_max))   # sign with most delays at max_pct
    n_at_max     = count_at_max[best_s]

    delay_total = np.array([tr + tt for tr, tt in DELAY_GRID])
    sign_pct    = pct_above[:, best_s]
    sign_margin = margin[:, best_s]

    # Dominant candidates: tied at max_pct for best_s with positive margin
    at_max    = np.where(sign_pct == max_pct)[0]
    dominant  = [int(d) for d in at_max if sign_margin[d] > 0]

    # Fallback best_d: pick whichever delay has the smallest tR+tT
    fallback_d = int(at_max[np.argmin(delay_total[at_max])])

    # Pre-filter: weak signal or no positive-margin candidates
    uncertain = (max_pct < PCT_THRESH) or (len(dominant) == 0)

    surr_p_rain     = None
    surr_p_tmean    = None
    surr_p_combined = None
    best_d          = fallback_d   # overridden below if a surrogate winner is found

    # --- surrogate test (commented out, re-enable to validate) ---
    # if not uncertain:
    #     surr_results = Parallel(n_jobs=-1)(
    #         joblib_delayed(_test_dominant_delay)(
    #             d_idx, *DELAY_GRID[d_idx], df, pair_idx, best_s,
    #             float(sign_pct[d_idx]), float(all_thres[d_idx]), N_SURR
    #         )
    #         for d_idx in dominant
    #     )
    #     passing = []
    #     for d_idx, p_r, p_t, p_c in surr_results:
    #         tr, tt = DELAY_GRID[d_idx]
    #         print(f"    tR={tr} tT={tt}: p_rain={p_r:.3f} p_tmean={p_t:.3f} p_combined={p_c:.3f}"
    #               + ("  ok" if p_c < 0.05 else "  nope"))
    #         if p_c < 0.05:
    #             passing.append((d_idx, p_r, p_t, p_c))
    #     if len(passing) == 0:
    #         uncertain = True
    #     else:
    #         p_idxs = np.array([p[0] for p in passing])
    #         winner = passing[int(np.argmin(delay_total[p_idxs]))]
    #         best_d, surr_p_rain, surr_p_tmean, surr_p_combined = winner

    if not uncertain:
        # pick best_d from dominant: smallest tR+tT
        best_d = dominant[int(np.argmin(delay_total[np.array(dominant)]))]

    best_tau_R, best_tau_T = DELAY_GRID[best_d]
    best_sign              = SIGN_COMBOS[best_s]
    best_pct               = pct_above[best_d, best_s]
    best_thres             = all_thres[best_d]
    best_margin            = margin[best_d, best_s]

    # contributing pairs: R × T×(T-1) where T is interpolated series length
    T_interp          = len(all_t_fit[best_d])
    R_final           = float(all_R[best_d][pair_idx, best_s, -1])
    n_contributing    = int(round(R_final * T_interp * (T_interp - 1)))
    total_possible    = T_interp * (T_interp - 1)

    print(f"\n  {sign_label(best_sign)}  tR={best_tau_R} tT={best_tau_T}  "
          f"pct={best_pct:.1%}  margin={best_margin:.3f}  "
          f"[{n_at_max}/{len(DELAY_GRID)} delays tied at top]  "
          f"pairs={n_contributing}/{total_possible} ({R_final:.1%})"
          + ("  (weak)" if uncertain else ""))

    os.makedirs("figures/region_plots", exist_ok=True)

    best_S  = all_S[best_d][pair_idx, best_s, :]
    t_fit   = all_t_fit[best_d]
    months  = t_fit[K_MIN:]
    offset  = max(best_tau_R, best_tau_T)   # trimmed series starts this many months in
    dates   = [datetime(START_YEAR + (int(m - 1) + offset) // 12,
                        ((int(m - 1) + offset) % 12) + 1, 1)
               for m in months]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates, best_S, color="steelblue", linewidth=1.5)
    ax.axhline(best_thres, color="black", linewidth=0.9, linestyle="--",
               label=f"threshold={best_thres:.2f}")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle=":")
    ax.set_ylabel("S (cumulative)")
    ax.set_xlabel("Time")
    ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    fig.autofmt_xdate()
    fig.suptitle(
        f"{region} — Dominant: {sign_label(best_sign)}, "
        f"τR={best_tau_R} mo, τT={best_tau_T} mo  "
        f"({best_pct:.1%} above threshold)",
        fontsize=12
    )
    out1 = f"figures/region_plots/{region}_delayed_Sk.png"
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out1}")

    # --- Figure 2: 4×4 delay heatmap ---
    # Cell = max pct_above over all sign combos for that delay
    heatmap_vals = pct_above.max(axis=1).reshape(4, 4)   # rows=τR, cols=τT

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(heatmap_vals, cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels([0, 1, 2, 3])
    ax.set_yticks(range(4)); ax.set_yticklabels([0, 1, 2, 3])
    ax.set_xlabel("τT — TMEAN delay (months)")
    ax.set_ylabel("τR — RAINFALL delay (months)")
    ax.set_title(f"{region}\n% time above threshold (best sign per delay)")

    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{heatmap_vals[i, j]:.2f}",
                    ha="center", va="center", fontsize=8)

    # Highlight winning cell
    ax.add_patch(mpatches.Rectangle(
        (best_tau_T - 0.5, best_tau_R - 0.5), 1, 1,
        fill=False, edgecolor="blue", linewidth=2.5
    ))

    fig.colorbar(im, ax=ax, label="fraction above threshold")
    plt.tight_layout()
    out2 = f"figures/region_plots/{region}_delay_heatmap.png"
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out2}")

    return {
        "region": region,
        "best_tau_R": best_tau_R,
        "best_tau_T": best_tau_T,
        "best_sign": sign_label(best_sign),
        "pct_above": best_pct,
        "margin": best_margin,
        "n_at_max": n_at_max,
        "n_contributing": n_contributing,
        "total_possible": total_possible,
        "R_final": R_final,
        "uncertain": uncertain,
        "surr_p_rain": surr_p_rain,
        "surr_p_tmean": surr_p_tmean,
        "surr_p_combined": surr_p_combined,
    }


def main():
    csv_files = sorted(glob.glob("Time_series/timeseries_region_*.csv"))
    print(f"got {len(csv_files)} regions")
    summary = []
    for csv_path in csv_files:
        try:
            result = run_region_delayed(csv_path)
            summary.append(result)
        except Exception as e:
            print(f"!! failed [{os.path.basename(csv_path)}]: {e}")

    sign_order    = {"(+,+)": 0, "(+,-)": 1, "(-,+)": 2, "(-,-)": 3}
    all_sorted    = sorted(summary, key=lambda r: sign_order.get(r["best_sign"], 99))

    header  = (f"{'Region':<35} {'tR':>4} {'tT':>4} {'Sign':>8}"
               f" {'%Above':>8} {'Margin':>7} {'N@max':>5} {'Pairs%':>7}")
    divider = "-" * 83

    print("\n\nresults by regulation type")
    print(header)
    print(divider)
    current_sign = None
    for r in all_sorted:
        if r["best_sign"] != current_sign:
            if current_sign is not None:
                print()
            current_sign = r["best_sign"]
        flag = "  *" if r["uncertain"] else ""
        print(f"{r['region']:<35} {r['best_tau_R']:>4} {r['best_tau_T']:>4} "
              f"{r['best_sign']:>8} {r['pct_above']:>7.1%} {r['margin']:>7.3f} "
              f"{r['n_at_max']:>5} {r['R_final']:>7.1%}{flag}")
    print("\n* weak signal (pct < 50% or margin <= 0)")


if __name__ == "__main__":
    main()
