"""
Validates the conditional driver test (prof's suggestion iii, implemented in
philippines_conditional_temp_test.py) against known synthetic ground truth,
the same way synthetic_gap_test_validation.py validated the gap test.

Idea being tested: restrict to pairs of time points where one driver barely
changed (|X(t1)-X(t2)| < epsilon), and only CLOSE-IN-TIME pairs (a small
window of steps apart, not any pair anywhere in the series). At those pairs
that driver is ~constant, so if the OTHER driver still predicts the direction
of dD/dt there, that's a genuine independent effect - not just riding along
on the held driver's real signal.

Two ground-truth scenarios (same sin+noise signal construction as
synthetic_1d_regulation_test.py):

  1D  (only_rain_real): dD/dt = -R only. T never enters the true derivative.
  2D  (both_real):       dD/dt = -R - T. Both are genuinely, independently real.

Runs the test in BOTH directions for each scenario:
  hold R, test T   (does T show an independent effect once R is fixed?)
  hold T, test R   (does R show an independent effect once T is fixed?)

Expected pattern if the test works:
  1D scenario:  hold R/test T -> NOT significant (T is genuinely irrelevant)
                hold T/test R -> significant (R is the one real driver)
  2D scenario:  hold R/test T -> significant
                hold T/test R -> significant (both directions, since both are real)

Also compares two window sizes (how many steps apart still counts as "close
in time") to check how sensitive the result is to that choice.

Writes into figures/synthetic_conditional_test/:
    synthetic_conditional_validation.txt
    synthetic_conditional_validation.csv
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from general_inference import compute_RDS_general
from synthetic_1d_regulation_test import make_1d_data, N_POINTS

OUT_DIR = "figures/synthetic_conditional_test"
N_TRIALS = 30
N_SURR = 200
ALPHA = 0.05
DT = 1.0

WINDOWS = [1, 2, 3]    # steps apart still counted as "close in time" - compare all three
EPS_PERCENTILE = 10    # held driver "near constant" = bottom 10% of |diff| among close pairs
MIN_PAIRS = 10


def make_2d_data(seed):
    """dD/dt = -R - T: both rain AND temp genuinely, independently regulate D.
    Same base signal construction as make_1d_data, just T actually enters the
    true derivative this time instead of being irrelevant noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(N_POINTS)
    R = np.sin(2 * np.pi * 10 * t / N_POINTS + rng.uniform(0, 2 * np.pi))
    T = np.sin(2 * np.pi * 7 * t / N_POINTS + rng.uniform(0, 2 * np.pi))
    R = R + rng.standard_normal(N_POINTS) * R.std() / 5
    T = T + rng.standard_normal(N_POINTS) * T.std() / 5

    deriv = -1.0 * R - 1.0 * T              # true 2D regulation: both matter
    noise = rng.standard_normal(N_POINTS) * deriv.std() / 3.0
    D_star = np.cumsum(deriv + noise)
    return R, T, D_star


SCENARIOS = {
    "1D (rain only real, temp irrelevant)": make_1d_data,
    "2D (rain AND temp both real)": make_2d_data,
}

# (held_name, tested_name) - which variable is fixed vs which is being tested,
# for each direction we run
DIRECTIONS = [("R", "T"), ("T", "R")]


def conditional_pair_mask(held, n, window):
    idx = np.arange(n)
    close = np.abs(idx[:, None] - idx[None, :]) <= window
    np.fill_diagonal(close, False)
    held_diff = np.abs(held[:, None] - held[None, :])
    eps = np.percentile(held_diff[close], EPS_PERCENTILE)
    mask = close & (held_diff < eps)
    return mask, eps


def conditional_score(tested, D_star, mask):
    score_list = compute_RDS_general([tested], D_star, dt=DT, type_self=-1)  # (T,T,2)
    scores = []
    for sign_idx in range(2):
        s = score_list[:, :, sign_idx][mask]
        denom = np.sum(np.abs(s))
        scores.append(float(np.sum(s) / denom) if denom > 0 else 0.0)
    return scores  # [tested(+)|held score, tested(-)|held score]


def run_trial(seed, gen_fn, held_name, tested_name, window):
    R, T, D_star = gen_fn(seed)
    held, tested = (R, T) if held_name == "R" else (T, R)
    n = len(held)
    mask, eps = conditional_pair_mask(held, n, window)
    n_pairs = int(np.sum(mask))
    label = f"{tested_name}|{held_name}"

    if n_pairs < MIN_PAIRS:
        return {"trial": seed, "n_pairs": n_pairs, "eps": eps, "label": label,
                "verdict": "inconclusive (too few pairs)", "sig_pos": False, "sig_neg": False}

    real_scores = conditional_score(tested, D_star, mask)
    rng = np.random.RandomState(seed)
    null_pos = np.empty(N_SURR)
    null_neg = np.empty(N_SURR)
    for i in range(N_SURR):
        tested_surr = rng.permutation(tested)
        s = conditional_score(tested_surr, D_star, mask)
        null_pos[i], null_neg[i] = s[0], s[1]

    p_pos = (1 + int(np.sum(null_pos >= real_scores[0]))) / (1 + N_SURR)
    p_neg = (1 + int(np.sum(null_neg >= real_scores[1]))) / (1 + N_SURR)
    sig_pos, sig_neg = p_pos < ALPHA, p_neg < ALPHA

    if sig_pos and not sig_neg:
        verdict = f"{tested_name}(+)|{held_name}: significant independent effect"
    elif sig_neg and not sig_pos:
        verdict = f"{tested_name}(-)|{held_name}: significant independent effect"
    elif sig_pos and sig_neg:
        verdict = "both signs significant (ambiguous direction)"
    else:
        verdict = f"neither significant (no independent {tested_name} effect found)"

    return {"trial": seed, "n_pairs": n_pairs, "eps": eps, "label": label,
            "score_pos": real_scores[0], "score_neg": real_scores[1],
            "p_pos": p_pos, "p_neg": p_neg,
            "sig_pos": sig_pos, "sig_neg": sig_neg, "verdict": verdict,
            "_null_pos": null_pos, "_null_neg": null_neg}


def pick_example(rows, expect_significant):
    """pick a trial that worked as intended: if a real effect is expected,
    prefer one that was correctly detected; if no effect is expected, prefer
    one that correctly stayed quiet. falls back to the closest-call trial if
    none match exactly."""
    scored = [r for r in rows if "_null_pos" in r]
    if not scored:
        return None
    if expect_significant:
        hits = [r for r in scored if r["sig_pos"] or r["sig_neg"]]
        pool = hits if hits else scored
        return min(pool, key=lambda r: min(r["p_pos"], r["p_neg"]))
    else:
        hits = [r for r in scored if not r["sig_pos"] and not r["sig_neg"]]
        pool = hits if hits else scored
        return max(pool, key=lambda r: min(r["p_pos"], r["p_neg"]))


def plot_window_examples(window, examples, out_path):
    """4-panel figure for one window: one example trial per (scenario,
    direction) test, showing the real score against its permutation null -
    each picked to illustrate the test working as intended."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for ax, (title, r) in zip(axes, examples.items()):
        if r is None:
            ax.text(0.5, 0.5, "no scored trials", ha="center", va="center")
            ax.set_xticks([]); ax.set_yticks([])
            continue
        # show whichever sign was the closest call (smallest p) - representative
        # either way, whether that sign ended up significant or not
        use_pos = r["p_pos"] <= r["p_neg"]
        null = r["_null_pos"] if use_pos else r["_null_neg"]
        real = r["score_pos"] if use_pos else r["score_neg"]
        pval = r["p_pos"] if use_pos else r["p_neg"]
        sig = r["sig_pos"] if use_pos else r["sig_neg"]
        sign_label = "(+)" if use_pos else "(-)"

        ax.hist(null, bins=25, color="steelblue", alpha=0.75, edgecolor="white")
        ax.axvline(real, color="crimson", linewidth=2, label=f"real score = {real:.3f}")
        result = "significant" if sig else "not significant"
        ax.set_title(f"{title}\ntrial {r['trial']} {sign_label}: p = {pval:.3f} ({result})",
                     fontsize=9)
        ax.legend(fontsize=8)
        ax.set_xlabel("scores from shuffled data")
    fig.suptitle(f"window = {window}: real score vs scores from shuffled data, "
                 f"one example trial per test", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = []
    p = lines.append
    p("conditional driver test validation on synthetic ground truth")
    p(f"trials={N_TRIALS}  N_surr={N_SURR}  alpha={ALPHA}  windows={WINDOWS}  "
      f"eps={EPS_PERCENTILE}th pct  min_pairs={MIN_PAIRS}")
    p("")
    p("for each scenario and each direction: hold one driver ~constant (close-in-")
    p("time pairs, small difference), test whether the OTHER driver still predicts")
    p("dD/dt there. ground truth tells us the right answer, so we can check the")
    p("test against it directly, in both directions and at two window sizes.")
    p("")

    all_rows = []
    for window in WINDOWS:
        p(f"===== window = {window} step(s) =====")
        p("")
        examples = {}
        for name, gen_fn in SCENARIOS.items():
            for held_name, tested_name in DIRECTIONS:
                label = f"{tested_name}|{held_name}"
                rows = [run_trial(seed, gen_fn, held_name, tested_name, window)
                        for seed in range(N_TRIALS)]
                for r in rows:
                    r["scenario"] = name
                    r["window"] = window
                all_rows += rows

                is_1d = "1D" in name
                expect_significant = not (is_1d and tested_name == "T")
                short_name = "1D" if is_1d else "2D"
                examples[f"{short_name}: {label}"] = pick_example(rows, expect_significant)

                n_detected = sum(r.get("sig_pos") or r.get("sig_neg") for r in rows)
                n_inconclusive = sum(r["verdict"] == "inconclusive (too few pairs)" for r in rows)
                n_scored = N_TRIALS - n_inconclusive
                rate = n_detected / n_scored if n_scored else 0

                p(f"scenario: {name}   direction: hold {held_name}, test {tested_name} ({label})")
                if n_scored:
                    p(f"  detected a significant {tested_name}|{held_name} effect: "
                      f"{n_detected}/{n_scored} scored trials ({100*rate:.0f}%)")
                else:
                    p("  no scored trials")
                if n_inconclusive:
                    p(f"  inconclusive (too few pairs): {n_inconclusive}/{N_TRIALS}")

                # expected ground truth per scenario/direction
                is_1d = "1D" in name
                expect_significant = not (is_1d and tested_name == "T")
                if expect_significant:
                    if rate > 0.7:
                        p(f"  -> correct: {tested_name} is truly real here and was detected "
                          f"{100*rate:.0f}% of the time (good power).")
                    else:
                        p(f"  -> only {100*rate:.0f}% power - a real independent {tested_name} "
                          f"effect was missed too often at this window.")
                else:
                    if rate < 0.2:
                        p(f"  -> correct: {tested_name} is genuinely irrelevant here and the test "
                          f"stayed quiet {100*(1-rate):.0f}% of the time (low false-positive rate).")
                    else:
                        p(f"  -> {100*rate:.0f}% false-positive rate is too high - the test invents "
                          f"an independent {tested_name} effect too often when there isn't one.")
                p("")

        plot_path = f"{OUT_DIR}/null_examples_window{window}.png"
        plot_window_examples(window, examples, plot_path)
        p(f"example null-distribution plot: {os.path.basename(plot_path)}")
        p("")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/synthetic_conditional_validation.txt", "w") as f:
        f.write(text + "\n")
    print(text)

    csv_rows = [{k: v for k, v in r.items() if not k.startswith("_null")} for r in all_rows]
    pd.DataFrame(csv_rows).to_csv(f"{OUT_DIR}/synthetic_conditional_validation.csv", index=False)
    print(f"\nwrote {OUT_DIR}/synthetic_conditional_validation.txt, "
          f"synthetic_conditional_validation.csv, and null_examples_window{{1,2,3}}.png")


if __name__ == "__main__":
    main()
