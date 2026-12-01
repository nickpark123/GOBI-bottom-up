"""
Conditional driver test (prof's suggestion iii): for a province where two
regulation types conflict but share ONE driver's sign, is the OTHER
(varying-sign) driver a genuine independent effect, or is its apparent sign
just riding along with the shared driver's real, strong effect?

e.g. (R+,T+) vs (R+,T-) share the rain sign - is temperature independent of
rain, or just noise picked up because rain's signal is strong? Restrict to
time-point pairs close together (within WINDOW_MONTHS) where the SHARED
driver barely changed - if the VARYING driver still predicts the direction
of the case-rate change there, that's a genuine conditional effect.

Auto-detects, per conflicting province, which driver to hold constant
(the one with a shared sign across its competing types) and which to test
(the one that varies) - covers both directions:
    same rain sign, temp varies  -> hold rain, test T(+)|R vs T(-)|R
    same temp sign, rain varies  -> hold temp, test R(+)|T vs R(-)|T

Reuses general_inference.compute_RDS_general with D=1 (the tested driver
only) to get the per-pair scored/masked/signed values (same scoring
convention as the rest of the pipeline), then applies the extra (time-close,
held-driver-near-constant) pair mask on top of it, instead of the usual
threshold-based pair selection.

Significance: shuffle the TESTED driver only (the held driver and cases are
untouched - the pair mask itself doesn't depend on the tested driver, so it
stays fixed), recompute the same conditional score on surrogates, compare.

Decision per province:
  only tested(+) sig   -> genuine positive independent effect
  only tested(-) sig   -> genuine negative independent effect
  both sig             -> apply the gap test to see if one direction dominates
  neither sig          -> "ambiguous" (held-driver-only, tested driver not independent)
  too few usable pairs -> inconclusive

Writes into figures/philippines_conditional_temp/:
    conditional_driver_results.csv
    conditional_driver_results.txt
"""
import os
import tempfile

import numpy as np
import pandas as pd

from all_countries import get_province_df
from delay_utils import apply_raw_delay
from general_inference import compute_RDS_general
from interpolation_module import run as run_interpolation

CANDIDATES_CSV = "figures/surrogate_results/Southeast_Asia/PHILIPPINES.csv"
PROVINCE_MAP_CSV = "figures/regulation_maps_both_pass/province_map.csv"
DATA_CSV = "Time_series/Southeast Asia/PHILIPPINES/data.csv"
OUT_DIR = "figures/philippines_conditional_temp"

TYPE_SELF = -1
DT = 0.1
WINDOW_MONTHS = 1
WINDOW_STEPS = int(WINDOW_MONTHS / DT)  # close-in-time pair cutoff
EPS_PERCENTILE = 10  # held driver "near constant" = bottom 10% of |diff| among close pairs
MIN_PAIRS = 30        # below this, call it inconclusive
N_SURR = 200
ALPHA = 0.05


def find_conflicting_provinces():
    """Every Philippines province conflicting under the loose rule that shares
    exactly one driver's sign across its competing types - the pattern this
    test targets. Returns which driver to hold and which to test, per
    province, plus each competing type's own best (tlag, rlag)."""
    pm = pd.read_csv(PROVINCE_MAP_CSV)
    conf = pm[(pm.country == "PHILIPPINES") & (pm.status == "conflicting")]
    raw = pd.read_csv(CANDIDATES_CSV)

    out = []
    for _, row in conf.iterrows():
        province = row["province"]
        types = row["passing_types"].split("|")
        r_signs = {t.strip("()").split(",")[0] for t in types}
        t_signs = {t.strip("()").split(",")[1] for t in types}
        if len(r_signs) == 1 and len(t_signs) > 1:
            hold, test = "rain", "temp"
        elif len(t_signs) == 1 and len(r_signs) > 1:
            hold, test = "temp", "rain"
        else:
            continue  # shares neither or both signs - not this test's pattern

        sub = raw[(raw.province == province) & (raw.sign.isin(types)) &
                  (raw.significant_both.astype(str) == "True")]
        if sub.empty:
            continue
        best = sub.loc[sub["best_sk"].idxmax()]
        out.append({"province": province, "hold": hold, "test": test,
                    "tlag": int(best.tlag), "rlag": int(best.rlag), "types": types})
    return out


def load_interpolated(province, tlag, rlag):
    base_df = get_province_df(DATA_CSV, province)[0]
    d = apply_raw_delay(base_df, rlag, tlag)  # (df, tau_R, tau_T)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = os.path.join(tmpdir, "region.csv")
        d.to_csv(tmp_csv, index=False)
        interp_file = run_interpolation(tmp_csv, DT, out_dir=tmpdir, force_method="spline")
        data = np.load(interp_file, allow_pickle=True)
        y_norm = data["y_norm"]
        var_names = data["var_names"].tolist()
    r_idx = var_names.index("y2_RAINFALL")
    t_idx = var_names.index("y1_TMEAN")
    c_idx = var_names.index("y4_CASES")
    return y_norm[:, r_idx], y_norm[:, t_idx], y_norm[:, c_idx]  # R, T, D


def conditional_pair_mask(held, n):
    """time-close AND held-driver-near-constant pair mask, shape (n, n)."""
    idx = np.arange(n)
    close = np.abs(idx[:, None] - idx[None, :]) <= WINDOW_STEPS
    np.fill_diagonal(close, False)
    held_diff = np.abs(held[:, None] - held[None, :])
    if not np.any(close):
        return np.zeros((n, n), dtype=bool), 0.0
    eps = np.percentile(held_diff[close], EPS_PERCENTILE)
    mask = close & (held_diff < eps)
    return mask, eps


def conditional_score(tested, D, mask):
    """tested(+)|held and tested(-)|held scores on the masked pair subset, via
    compute_RDS_general(D=1, type_self=-1) - same scoring convention as the
    rest of the pipeline, just aggregated over our own pair mask."""
    score_list = compute_RDS_general([tested], D, dt=DT, type_self=TYPE_SELF)  # (T,T,2)
    scores = []
    for sign_idx in range(2):
        s = score_list[:, :, sign_idx][mask]
        denom = np.sum(np.abs(s))
        scores.append(float(np.sum(s) / denom) if denom > 0 else 0.0)
    return scores  # [tested(+)|held score, tested(-)|held score]


def run_province(item):
    province = item["province"]
    R, T, D = load_interpolated(province, item["tlag"], item["rlag"])
    held, tested = (R, T) if item["hold"] == "rain" else (T, R)
    n = len(held)
    mask, eps = conditional_pair_mask(held, n)
    n_pairs = int(np.sum(mask))
    label = f"{item['test'][0].upper()}|{item['hold'][0].upper()}"  # e.g. "T|R" or "R|T"

    if n_pairs < MIN_PAIRS:
        return {"province": province, "hold": item["hold"], "test": item["test"],
                "n_pairs": n_pairs, "verdict": "inconclusive (too few pairs)"}

    real_scores = conditional_score(tested, D, mask)

    null_pos = np.empty(N_SURR)
    null_neg = np.empty(N_SURR)
    rng = np.random.RandomState(hash(province) % (2**31))
    for i in range(N_SURR):
        tested_surr = rng.permutation(tested)
        s = conditional_score(tested_surr, D, mask)
        null_pos[i], null_neg[i] = s[0], s[1]

    p_pos = (1 + int(np.sum(null_pos >= real_scores[0]))) / (1 + N_SURR)
    p_neg = (1 + int(np.sum(null_neg >= real_scores[1]))) / (1 + N_SURR)
    sig_pos, sig_neg = p_pos < ALPHA, p_neg < ALPHA

    if sig_pos and not sig_neg:
        verdict = f"{label.replace('|', '(+)|')}: genuine positive independent effect"
    elif sig_neg and not sig_pos:
        verdict = f"{label.replace('|', '(-)|')}: genuine negative independent effect"
    elif sig_pos and sig_neg:
        gap = real_scores[0] - real_scores[1]
        gap_null = null_pos - null_neg
        p_gap = (1 + int(np.sum(np.abs(gap_null) >= abs(gap)))) / (1 + N_SURR)
        verdict = (f"both significant, gap {'resolves' if p_gap < ALPHA else 'does NOT resolve'} "
                   f"which direction dominates (p_gap={p_gap:.3f})")
    else:
        verdict = f"{item['test']}-ambiguous (neither direction independently significant)"

    return {
        "province": province, "hold": item["hold"], "test": item["test"],
        "n_pairs": n_pairs, "eps": eps, "label": label,
        "score_pos": real_scores[0], "score_neg": real_scores[1],
        "p_pos": p_pos, "p_neg": p_neg,
        "sig_pos": sig_pos, "sig_neg": sig_neg, "verdict": verdict,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    provinces = find_conflicting_provinces()
    print(f"conditional driver test: {len(provinces)} candidate provinces "
          f"(window={WINDOW_MONTHS}mo, eps={EPS_PERCENTILE}th pct, N_surr={N_SURR})\n",
          flush=True)

    rows = []
    for i, item in enumerate(provinces):
        print(f"[{i+1}/{len(provinces)}] {item['province']}  "
              f"hold={item['hold']} test={item['test']}  "
              f"tlag={item['tlag']} rlag={item['rlag']}", flush=True)
        row = run_province(item)
        rows.append(row)
        print(f"  {row['verdict']}\n", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/conditional_driver_results.csv", index=False)

    lines = []
    p = lines.append
    p("conditional driver test (prof's suggestion iii)")
    p(f"window={WINDOW_MONTHS} month(s)  eps={EPS_PERCENTILE}th percentile of |diff|  "
      f"min_pairs={MIN_PAIRS}  N_surr={N_SURR}  alpha={ALPHA}")
    p("")
    p("for each province, hold the shared-sign driver ~constant (close-in-time pairs,")
    p("small difference) and test whether the varying-sign driver still predicts the")
    p("case-rate direction there - a genuine independent effect, not just riding on")
    p("the held driver's real signal.")
    p("")
    for _, r in out.iterrows():
        p(f"{r['province']}  (hold={r['hold']}, test={r['test']})")
        if pd.notna(r.get("score_pos", np.nan)):
            p(f"  pairs used: {int(r['n_pairs'])}   {r['label']}(+): score={r['score_pos']:.3f} "
              f"p={r['p_pos']:.3f}   {r['label']}(-): score={r['score_neg']:.3f} p={r['p_neg']:.3f}")
        else:
            p(f"  pairs used: {int(r['n_pairs'])}")
        p(f"  -> {r['verdict']}")
        p("")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/conditional_driver_results.txt", "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"wrote {OUT_DIR}/conditional_driver_results.csv and conditional_driver_results.txt")


if __name__ == "__main__":
    main()
