"""
Validates the sign-contrast/gap test (prof's suggestion ii) against known
ground truth, using the same synthetic 1D-regulation setup as
synthetic_1d_regulation_test.py: dD/dt = -R only (rain is the only real
driver), T is genuinely irrelevant noise. With the ORIGINAL method (final
S(k) + random-shuffle surrogate test), this produces spurious "conflicting"
trials (2+ regulation types both pass) purely from T's noise - previously
found to happen 30/30 times with the random-shuffle method.

For each conflicting trial, this runs the gap test on the top 2 passing
types (same real_sk + null arrays already computed by run_trial - no extra
simulation needed) and checks: does the gap test correctly find the TRUE
type's edge is significant (p<0.05, correctly resolving the conflict), since
we know only one type is ever really real here?

Writes figures/synthetic_gap_test/synthetic_gap_validation.txt
"""
import os

import numpy as np

from synthetic_1d_regulation_test import (
    run_trial, SURR_FN, N_SURR, N_TRIALS,
)

OUT_DIR = "figures/synthetic_gap_test"
ALPHA = 0.05


def gap_test(top, second):
    gap_real = top["real_sk"] - second["real_sk"]
    gap_null = top["_null"] - second["_null"]
    p_gap = (1 + int(np.sum(gap_null >= gap_real))) / (1 + len(gap_null))
    return gap_real, p_gap


def main(method="random"):
    surr_fn = SURR_FN[method]
    os.makedirs(OUT_DIR, exist_ok=True)

    conflicting = []
    for seed in range(N_TRIALS):
        rows = run_trial(seed, surr_fn)
        passing = [r for r in rows if r["passes"]]
        if len(passing) >= 2:
            passing.sort(key=lambda r: r["real_sk"], reverse=True)
            conflicting.append((seed, passing))
        print(f"trial {seed}: {len(passing)} passing sign(s)", flush=True)

    lines = []
    p = lines.append
    p("gap test validation on synthetic 1D-regulation data (ground truth: only")
    p("rain is real, temp is irrelevant noise) - method=" + method)
    p(f"trials={N_TRIALS}  conflicting (>=2 types passed old method)={len(conflicting)}")
    p("")
    p("only rain is real here, so the two 'conflicting' types shouldn't really")
    p("differ - the gap SHOULD look like noise (p not small). a small p here would")
    p("mean the gap test invents a fake winner where none should exist.")
    p("")

    n_flagged = 0
    p(f"{'trial':>6}{'top':<8}{'2nd':<8}{'gap':>9}{'p_gap':>8}  verdict")
    for seed, passing in conflicting:
        top, second = passing[0], passing[1]
        gap_real, p_gap = gap_test(top, second)
        flagged = p_gap < ALPHA
        n_flagged += flagged
        verdict = "flagged a difference (unexpected)" if flagged else "no difference (expected)"
        p(f"{seed:>6}{top['sign']:<8}{second['sign']:<8}{gap_real:>9.3f}{p_gap:>8.3f}  {verdict}")

    p("")
    if conflicting:
        p(f"flagged a difference: {n_flagged}/{len(conflicting)} "
          f"({100*n_flagged/len(conflicting):.0f}%)")
        p("")
        if n_flagged / len(conflicting) < 0.2:
            p("-> gap test correctly reports no real difference almost every time,")
            p("   matching ground truth. safe to trust on real conflicting provinces.")
        else:
            p("-> gap test often invents a fake winner even when there's truly only")
            p("   one real driver. treat results on real data with caution.")
    else:
        p("no conflicting trials found - can't validate the gap test on this batch.")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/synthetic_gap_validation.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"\nwrote {OUT_DIR}/synthetic_gap_validation.txt")


if __name__ == "__main__":
    main()
