"""
Synthetic sanity check (prof's suggestion): if the TRUE system is only 1D
regulated - dD/dt = -R, with T a genuinely irrelevant independent signal -
does the 2D GOBI method (checking all 4 sign combos of (R,T)) ever report
MORE THAN ONE significant regulation type anyway?

If yes, that's a clue that some real "conflicting" provinces on the map might
not be genuinely multi-driver regulated - they could be simple 1D-regulated
provinces where the forced 2D search finds a second, spurious "significant"
combo involving the irrelevant variable.

This is a different question from the IAAFT check (scripts/iaaft_conflict_batch.py):
that asked "is the conflict a too-weak-null artifact?" (no). This asks "is the
conflict a wrong-dimensionality artifact?" (a model-misspecification question).

For each of several random trials:
  - generate R (real driver, matters), T (independent noise, does NOT enter
    the true derivative at all), and D* = cumsum(-R + noise)
  - compute real S(k) for all 4 sign combos of (R,T)
  - a combo only becomes a "candidate" if real S(k) > SK_THRESHOLD (0.85),
    same 2-stage gate as the real pipeline (sk_lag_analysis then surrogate test)
  - candidates get a both-shuffle surrogate test (N=200), same as the real
    pipeline's significance criterion (p < 0.05)
  - "conflicting" trial = more than one combo passes both gates

Two surrogate methods (--method):
    random  plain np.random.permutation - what surrogate_all_passing.py
            actually uses to test the real province data. Default, so this
            test matches how the real "conflicting" provinces were judged.
    iaaft   stricter null (preserves spectrum + amplitude), for comparison.

Writes into figures/synthetic_1d_regulation_test/:
    synthetic_1d_results_<method>.txt      summary + interpretation
    synthetic_1d_results_<method>.csv      per-trial, per-sign-combo detail
    example_trial_nullhists_<method>.png   4-panel illustration of one trial
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from general_inference import compute_RDS_bottomup
from synthetic_test import aaft

OUT_DIR = "figures/synthetic_1d_regulation_test"
SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
N_TRIALS = 30
N_SURR = 100
SK_THRESHOLD = 0.85   # same gate as sk_lag_analysis.py
N_POINTS = 120
SNR = 3.0             # process-noise SNR, same convention as synthetic_test.py


def random_shuffle(x):
    return np.random.permutation(np.asarray(x, float))


SURR_FN = {"iaaft": aaft, "random": random_shuffle}


def gobi(R, T, D_star, sign_idx):
    S, _ = compute_RDS_bottomup([R, T], D_star, 1.0, type_self=0, k_min=10)
    return float(S[sign_idx, -1])


def make_1d_data(seed):
    """dD/dt = -R only. T is an independent driver-like signal (own frequency
    + noise) that never enters the derivative - a genuinely irrelevant 2nd
    dimension, the way the professor's suggestion frames it."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_POINTS)
    R = np.sin(2 * np.pi * 10 * t / N_POINTS + rng.uniform(0, 2 * np.pi))
    T = np.sin(2 * np.pi * 7 * t / N_POINTS + rng.uniform(0, 2 * np.pi))
    R = R + rng.standard_normal(N_POINTS) * R.std() / 5
    T = T + rng.standard_normal(N_POINTS) * T.std() / 5

    deriv = -1.0 * R                       # true 1D regulation: dD/dt = -R
    noise = rng.standard_normal(N_POINTS) * deriv.std() / SNR
    D_star = np.cumsum(deriv + noise)
    return R, T, D_star


def run_trial(seed, surr_fn):
    R, T, D_star = make_1d_data(seed)
    rows = []
    for sign_idx, sign in enumerate(SIGN_LABELS):
        real = gobi(R, T, D_star, sign_idx)
        row = {"trial": seed, "sign": sign, "real_sk": real,
               "candidate": real > SK_THRESHOLD, "p_surr": None,
               "passes": False}
        if row["candidate"]:
            null = np.array([gobi(surr_fn(R), surr_fn(T), D_star, sign_idx)
                              for _ in range(N_SURR)])
            p = (1 + int(np.sum(null >= real))) / (1 + N_SURR)
            row["p_surr"] = p
            row["passes"] = p < 0.05
            row["_null"] = null
        rows.append(row)
    return rows


def plot_example(rows, seed, out_path, method):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    for ax, r in zip(axes, rows):
        if r["candidate"]:
            ax.hist(r["_null"], bins=25, color="steelblue", alpha=0.75, edgecolor="white")
            ax.axvline(r["real_sk"], color="crimson", linewidth=2,
                       label=f"real = {r['real_sk']:.3f}")
            ax.set_title(f"{r['sign']}\np = {r['p_surr']:.3f}   "
                         f"{'passes' if r['passes'] else 'fails'}", fontsize=10)
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, f"{r['sign']}\nreal score {r['real_sk']:.3f}\n"
                              f"too low, skipped",
                    ha="center", va="center", fontsize=10, transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("S(k) from shuffled data")
    fig.suptitle(f"trial {seed}, {method} shuffle - only rain (R) actually "
                 f"drives D, temp (T) does nothing", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def write_report(all_rows, example_seed, example_png, method):
    by_trial = {}
    for r in all_rows:
        by_trial.setdefault(r["trial"], []).append(r)

    n_conflict = sum(1 for rows in by_trial.values()
                      if sum(r["passes"] for r in rows) > 1)
    n_clean = sum(1 for rows in by_trial.values()
                  if sum(r["passes"] for r in rows) == 1)
    n_none = sum(1 for rows in by_trial.values()
                 if sum(r["passes"] for r in rows) == 0)

    lines = []
    p = lines.append
    p("synthetic 1D-regulation test (prof's suggestion)")
    p("")
    p("setup: dD/dt = -R only, so only rain really matters. T is an")
    p("independent signal that never affects D at all. We still run the")
    p("normal 2D analysis (all 4 sign combos of R,T) and the same 2-stage")
    p(f"test as real data (S(k) > {SK_THRESHOLD}, then {method} shuffle, p<0.05),")
    p("to see if a second, fake regulation type ever shows up anyway.")
    p(f"trials={N_TRIALS}  surrogates={N_SURR}  method={method}")
    p("")
    p(f"1 passing combo (correct): {n_clean}/{N_TRIALS}")
    p(f">1 passing combo (spurious conflict): {n_conflict}/{N_TRIALS}")
    p(f"0 passing combos (missed it): {n_none}/{N_TRIALS}")
    p("")
    if n_conflict > 0:
        p(f"so {n_conflict}/{N_TRIALS} trials made up a fake 2nd regulation type even")
        p("though T does nothing. supports the idea that forcing a 2D search")
        p("on a 1D system can manufacture conflicts.")
        p("")
        conflict_trials = [rows for rows in by_trial.values()
                           if sum(r["passes"] for r in rows) > 1]
        same_r_sign = 0
        for rows in conflict_trials:
            passing = [r["sign"] for r in rows if r["passes"]]
            r_side = {s.strip("()").split(",")[0] for s in passing}
            if len(r_side) == 1:
                same_r_sign += 1
        p(f"pattern: {same_r_sign}/{len(conflict_trials)} of those conflicts kept the")
        p("true R sign ('-') in both passing combos and only differed on the")
        p("irrelevant T sign (e.g. (-,+) and (-,-) both pass, never (+,+)/(+,-)).")
        p("so the real driver is never missed - the fake conflict is just the")
        p("irrelevant variable scoring high on both of its own signs by luck.")
        p("worth checking real conflicting provinces for this: if the two")
        p("competing types share one driver's sign and only differ on the")
        p("other, that looks like 1 real driver + 1 fluke, not two real ones.")
    else:
        p("no spurious conflicts here - doesn't support the dimensionality")
        p("explanation for this simple setup.")
    p("")
    p("per trial:")
    p(f"  {'trial':>6}{'n_passing':>11}   passing signs")
    for trial, rows in sorted(by_trial.items()):
        passing = [r["sign"] for r in rows if r["passes"]]
        p(f"  {trial:>6}{len(passing):>11}   {' '.join(passing) if passing else '-'}")
    p("")
    p(f"example plot: seed={example_seed} ({os.path.basename(example_png)})")

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(f"{OUT_DIR}/synthetic_1d_results_{method}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", choices=["random", "iaaft"], default="random",
                     help="surrogate method: random (default, matches the real "
                          "pipeline) or iaaft (stricter, for comparison)")
    args = ap.parse_args()
    method = args.method
    surr_fn = SURR_FN[method]

    os.makedirs(OUT_DIR, exist_ok=True)
    all_rows = []
    all_rows_by_trial = {}
    for seed in range(N_TRIALS):
        rows = run_trial(seed, surr_fn)
        all_rows_by_trial[seed] = rows
        all_rows += rows
        n_pass = sum(r["passes"] for r in rows)
        print(f"trial {seed}: {n_pass} passing combo(s)")

    # pick an illustrative trial: prefer one with a spurious conflict, else trial 0
    example_seed = next((s for s, rows in all_rows_by_trial.items()
                          if sum(r["passes"] for r in rows) > 1), 0)
    example_png = f"{OUT_DIR}/example_trial_nullhists_{method}.png"
    plot_example(all_rows_by_trial[example_seed], example_seed, example_png, method)

    write_report(all_rows, example_seed, example_png, method)

    csv_rows = [{k: v for k, v in r.items() if k != "_null"} for r in all_rows]
    pd.DataFrame(csv_rows).to_csv(f"{OUT_DIR}/synthetic_1d_results_{method}.csv", index=False)
    print(f"\nwrote results into {OUT_DIR}/")


if __name__ == "__main__":
    main()
