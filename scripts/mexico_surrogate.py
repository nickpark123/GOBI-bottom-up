"""
AAFT (IAAFT) surrogate significance testing for Mexico states (monthly data).

For each state:
  1. Run the pipeline across all 16 lags x 4 signs; get final S(k) per cell + threshold.
  2. Select the (sign, lag) with the HIGHEST final S(k); only test it if it passes threshold.
  3. Leave-one-out IAAFT test on that cell: shuffle both / rain-only / temp-only (N=100).
  4. p = (1 + #{null >= real}) / (1 + N).  Save a 3-panel null figure + print a summary row.

Statistic: final S(k).  Surrogates: IAAFT (preserves spectrum + amplitude distribution).
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

from all_countries import get_province_df          # builds monthly state series (unit-converted)
from surrogate_test2 import run_pipeline
from surrogate_iaaft import iaaft
from delay_utils import apply_raw_delay, DELAY_GRID

MEX_CSV = "Time_series/North America/MEXICO/data.csv"
STATES  = None      # None = all states in the file; or a list e.g. ["MEXICO", "VERACRUZ"]
N       = 100
SIGN    = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
COND    = [("both", "Shuffle BOTH"), ("rain", "Shuffle RAIN only"), ("temp", "Shuffle TEMP only")]
OUT_DIR = "figures/mexico"
TXT_OUT = "figures/mexico/mexico_surrogate_results.txt"


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def best_passing_cell(df):
    """Return (best_final_S, (tr,tt), sign_idx, threshold, pair_idx, passes)."""
    best = (-9, None, None, None, None)
    thr = None
    for (tr, tt) in DELAY_GRID:
        d = apply_raw_delay(df, tr, tt)
        S, thr, names, pairs, _, _ = run_pipeline(d)
        pi = pidx(names, pairs)
        for s in range(4):
            sf = S[pi, s, -1]
            if sf > best[0]:
                best = (sf, (tr, tt), s, thr, pi)
    sf, lag, s, thr, pi = best
    return sf, lag, s, thr, pi, (sf > thr)


def null_for(d, pi, s, mode, n=N):
    r0 = d["y2_RAINFALL"].values.copy()
    t0 = d["y1_TMEAN"].values.copy()
    out = np.zeros(n)
    for i in range(n):
        su = d.copy()
        if mode in ("both", "rain"):
            su["y2_RAINFALL"] = iaaft(r0)
        if mode in ("both", "temp"):
            su["y1_TMEAN"] = iaaft(t0)
        Sn, _, _, _, _, _ = run_pipeline(su)
        out[i] = Sn[pi, s, -1]
    return out


def state_list():
    if STATES is not None:
        return STATES
    d = pd.read_csv(MEX_CSV)
    return sorted(d["province"].unique())


def write_txt(rows):
    """Write/overwrite the running results log."""
    with open(TXT_OUT, "w") as f:
        f.write("Mexico AAFT (IAAFT) surrogate testing, leave-one-out on final S(k)\n")
        f.write(f"N surrogates = {N}   statistic = final S(k)\n\n")
        f.write(f"{'state':18s} {'sign':6s} {'lag':9s} {'finalS':>7s} {'thr':>6s} "
                f"{'result':>8s} {'p_both':>7s} {'p_rain':>7s} {'p_temp':>7s}\n")
        for r in rows:
            st, sg, lag, sf, thr, res, pb, pr, pt = r
            sf = f"{sf:+.3f}" if sf is not None else "   -  "
            thr = f"{thr:.3f}" if thr is not None else "  -  "
            pb = f"{pb:.3f}" if pb is not None else "  -  "
            pr = f"{pr:.3f}" if pr is not None else "  -  "
            pt = f"{pt:.3f}" if pt is not None else "  -  "
            f.write(f"{st:18s} {sg:6s} {lag:9s} {sf:>7s} {thr:>6s} "
                    f"{res:>8s} {pb:>7s} {pr:>7s} {pt:>7s}\n")
        passed = sum(1 for r in rows if r[5] == "pass")
        nopass = sum(1 for r in rows if r[5] == "no pass")
        skipped = sum(1 for r in rows if r[5] == "skipped")
        f.write(f"\nthreshold pass: {passed}   below threshold: {nopass}   "
                f"skipped: {skipped}   total: {len(rows)}\n")


def run_state(state, seed):
    """Returns a summary row; always saves the leave-one-out null figure if a cell was found."""
    np.random.seed(seed)
    try:
        df, _, _ = get_province_df(MEX_CSV, state)
    except Exception as e:
        print(f"{state}: skipped ({e})", flush=True)
        return (state, "-", "-", None, None, "skipped", None, None, None)

    real_sf, (tr, tt), s, thr, pi, passes = best_passing_cell(df)
    result = "pass" if passes else "no pass"
    print(f"\n{state}: best {SIGN[s]}  tR={tr} tT={tt}  finalS={real_sf:+.3f}  "
          f"thr={thr:.3f}  {result.upper()}", flush=True)

    # Always run the leave-one-out null + save the figure (pass or not)
    d = apply_raw_delay(df, tr, tt)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    pvals = {}
    for col, (mode, label) in enumerate(COND):
        nl = null_for(d, pi, s, mode)
        p = (1 + np.sum(nl >= real_sf)) / (1 + N)
        pvals[mode] = p
        ax = axes[col]
        ax.hist(nl, bins=28, range=(-1, 1), density=True, color="steelblue",
                alpha=0.55, edgecolor="white", label="IAAFT null")
        if nl.std() > 1e-6:
            xs = np.linspace(-1, 1, 400)
            ax.plot(xs, gaussian_kde(nl, bw_method=0.25)(xs), color="steelblue", lw=1.8)
        ax.axvline(real_sf, color="crimson", lw=2.3, label=f"real = {real_sf:+.2f}")
        ax.set_xlim(-1, 1); ax.set_title(f"{label}\np = {p:.3f}", fontsize=12)
        ax.set_xlabel("final S(k)")
        if col == 0:
            ax.set_ylabel("density"); ax.legend(fontsize=9, loc="upper left")
        print(f"   {mode:5s}  p={p:.3f}", flush=True)
    tag = "PASS" if passes else "no pass"
    fig.suptitle(f"MEXICO / {state.title()}   {SIGN[s]}   (tR={tr}, tT={tt})   "
                 f"final S(k)={real_sf:+.2f}  thr={thr:.2f}  [{tag}]   "
                 f"IAAFT null (shuffle both / rain / temp)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    safe = state.replace(" ", "_")
    out = os.path.join(OUT_DIR, f"mexico_{safe}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"   SAVED {out}", flush=True)
    return (state, SIGN[s], f"tR{tr}_tT{tt}", real_sf, thr, result,
            pvals["both"], pvals["rain"], pvals["temp"])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    states = state_list()
    print(f"Running {len(states)} states\n", flush=True)
    rows = []
    for si, state in enumerate(states):
        rows.append(run_state(state, si + 1))
        write_txt(rows)   # rewrite after each state so partial progress is saved
    write_pass_by_shuffle(rows)
    print(f"\nDone. Results log: {TXT_OUT}", flush=True)


def write_pass_by_shuffle(rows):
    """Count surrogate significance (p < 0.05) per shuffle and write a small txt."""
    tested = [r for r in rows if r[5] != "skipped"]
    n = len(tested)
    cnt = {j: sum(1 for r in tested if r[j] is not None and r[j] < 0.05)
           for j in (6, 7, 8)}  # p_both, p_rain, p_temp
    out = os.path.join(OUT_DIR, "mexico_pass_by_shuffle.txt")
    with open(out, "w") as f:
        f.write("AAFT significance by shuffle (Mexico states), pass = p < 0.05\n")
        f.write(f"tested states: {n}\n\n")
        f.write(f"{'shuffle':8s} {'pass':>5s} {'no pass':>8s}\n")
        for lab, j in [("both", 6), ("rain", 7), ("temp", 8)]:
            f.write(f"{lab:8s} {cnt[j]:>5d} {n - cnt[j]:>8d}\n")
    print(f"   wrote {out}", flush=True)


if __name__ == "__main__":
    main()
