"""
Sign-contrast / gap test (prof's suggestion ii), on the ORIGINAL method: final
S(k) (the endpoint), not the standardized/integrated z-score.

For each Philippines province flagged "conflicting" (loose both-pass rule -
more than one regulation type independently passes), take its top 2 competing
types, EACH AT ITS OWN best-scoring lag (they're often different lags), and
test whether the real gap between them is bigger than a gap you'd expect by
chance:

    C_real = S_final(best type) - S_final(second-best type)

Null distribution: generate N surrogates independently for each type's own
lag (plain random shuffle - the original method), pair them up:

    gap_null_i = S_final(surrogate_i of best type) - S_final(surrogate_i of second type)

    p = fraction of gap_null >= C_real

p < 0.05  -> the top type's edge is real: conflict resolved, one type dominates
p >= 0.05 -> the two types are statistically indistinguishable: genuine tie

Writes into figures/philippines_gap_test/:
    gap_test_results.csv    per-province gap, p-value, verdict
    gap_test_results.txt    summary
"""
import multiprocessing as mp
import os
import signal
import time

import numpy as np
import pandas as pd

from all_countries import get_province_df
from delay_utils import apply_raw_delay
from surrogate_test2 import run_pipeline

CANDIDATES_CSV = "figures/surrogate_results/Southeast_Asia/PHILIPPINES.csv"
PROVINCE_MAP_CSV = "figures/regulation_maps_both_pass/province_map.csv"
DATA_CSV = "Time_series/Southeast Asia/PHILIPPINES/data.csv"
OUT_DIR = "figures/philippines_gap_test"
SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
N_SURR = 50
ALPHA = 0.05
FORCE_METHOD = "spline"  # spline always wins the interpolation search - skip it
N_WORKERS = max(1, os.cpu_count() - 1)

_stop_requested = False


def _handle_sigint(signum, frame):
    global _stop_requested
    if _stop_requested:
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        return
    _stop_requested = True
    print("\n\n[ctrl-c] finishing current work, then stopping and saving "
          "(press ctrl-c again to force quit immediately)...", flush=True)


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def _run_surrogate_task(args):
    d, method, pi, s_idx, seed = args
    rng = np.random.RandomState(seed)
    su = d.copy()
    su["y2_RAINFALL"] = rng.permutation(su["y2_RAINFALL"].values)
    su["y1_TMEAN"] = rng.permutation(su["y1_TMEAN"].values)
    Sn, _, _, _, _, _ = run_pipeline(su, force_method=method, silent=True)
    return Sn[pi, s_idx, -1]  # final value only - the ORIGINAL method's statistic


def find_conflicting_pairs():
    """Every Philippines province flagged conflicting under the loose
    (both-pass) rule, with its top-2 competing types and each type's own
    best-scoring (sign, tlag, rlag) cell from the raw candidate results."""
    pm = pd.read_csv(PROVINCE_MAP_CSV)
    conf = pm[(pm.country == "PHILIPPINES") & (pm.status == "conflicting")]
    raw = pd.read_csv(CANDIDATES_CSV)

    pairs = []
    for _, row in conf.iterrows():
        province = row["province"]
        types = row["passing_types"].split("|")
        cells = []
        for sign in types:
            sub = raw[(raw.province == province) & (raw.sign == sign) &
                      (raw.significant_both.astype(str) == "True")]
            if len(sub) == 0:
                continue
            best = sub.loc[sub["best_sk"].idxmax()]
            cells.append({"sign": sign, "tlag": int(best.tlag), "rlag": int(best.rlag),
                          "best_sk": float(best.best_sk)})
        if len(cells) >= 2:
            cells.sort(key=lambda c: c["best_sk"], reverse=True)
            pairs.append({"province": province, "top": cells[0], "second": cells[1]})
    return pairs


def real_and_surrogate_finals(pool, base_df, sign, tlag, rlag, task_offset):
    d = apply_raw_delay(base_df, rlag, tlag)  # (df, tau_R, tau_T)
    S_real, thres_S, names, pairs_, _, method = run_pipeline(
        d, force_method=FORCE_METHOD, silent=True)
    pi = pidx(names, pairs_)
    s_idx = SIGN_LABELS.index(sign)
    real_final = float(S_real[pi, s_idx, -1])

    tasks = [(d, method, pi, s_idx, task_offset + i) for i in range(N_SURR)]
    async_result = pool.map_async(_run_surrogate_task, tasks)
    surr_finals = np.array(async_result.get(timeout=3600))
    return real_final, surr_finals


def save_outputs(rows, final):
    if not rows:
        return None
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/gap_test_results.csv", index=False)

    lines = []
    p = lines.append
    p("sign-contrast / gap test on the ORIGINAL method (final S(k) endpoint)")
    p(f"N_surr={N_SURR}  alpha={ALPHA}  status: {'FINAL' if final else 'CHECKPOINT'}")
    p("")
    p("p < 0.05 -> top type's edge is real, conflict resolved (one type dominates)")
    p("p >= 0.05 -> top vs second type are statistically indistinguishable (genuine tie)")
    p("")
    p(f"{'province':<32}{'top':<7}{'2nd':<7}{'gap':>9}{'p':>8}  verdict")
    for _, r in out.iterrows():
        verdict = "RESOLVED (top dominates)" if r["significant"] else "GENUINE TIE"
        p(f"{r['province']:<32}{r['top_sign']:<7}{r['second_sign']:<7}"
          f"{r['gap']:>9.3f}{r['p_value']:>8.3f}  {verdict}")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/gap_test_results.txt", "w") as f:
        f.write(text + "\n")
    return text


def main():
    signal.signal(signal.SIGINT, _handle_sigint)
    os.makedirs(OUT_DIR, exist_ok=True)

    pairs = find_conflicting_pairs()
    print(f"philippines gap test: {len(pairs)} conflicting provinces, "
          f"N_surr={N_SURR}, workers={N_WORKERS}\n", flush=True)
    print("(ctrl-c any time to stop - whatever's been computed so far gets saved)\n",
          flush=True)

    rows = []
    t_start = time.time()
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for i, item in enumerate(pairs):
            if _stop_requested:
                break
            province, top, second = item["province"], item["top"], item["second"]
            print(f"[{i+1}/{len(pairs)}] {province}  "
                  f"{top['sign']}(t{top['tlag']}r{top['rlag']}) vs "
                  f"{second['sign']}(t{second['tlag']}r{second['rlag']})", flush=True)
            try:
                base_df = get_province_df(DATA_CSV, province)[0]
                real_top, surr_top = real_and_surrogate_finals(
                    pool, base_df, top["sign"], top["tlag"], top["rlag"], i * 1_000_000)
                real_2nd, surr_2nd = real_and_surrogate_finals(
                    pool, base_df, second["sign"], second["tlag"], second["rlag"],
                    i * 1_000_000 + 500_000)

                gap_real = real_top - real_2nd
                gap_null = surr_top - surr_2nd
                p_value = (1 + int(np.sum(gap_null >= gap_real))) / (1 + N_SURR)

                rows.append({
                    "province": province,
                    "top_sign": top["sign"], "top_tlag": top["tlag"], "top_rlag": top["rlag"],
                    "top_real_sk": real_top,
                    "second_sign": second["sign"], "second_tlag": second["tlag"],
                    "second_rlag": second["rlag"], "second_real_sk": real_2nd,
                    "gap": gap_real, "p_value": p_value, "significant": p_value < ALPHA,
                })
            except Exception as e:
                print(f"  FAILED: {e}", flush=True)

            elapsed = time.time() - t_start
            print(f"  done ({elapsed/60:.1f}m elapsed)\n", flush=True)
            save_outputs(rows, final=False)  # checkpoint after every province

    print(f"\n{'stopped early' if _stop_requested else 'done'} after "
          f"{(time.time()-t_start)/60:.1f} minutes", flush=True)
    text = save_outputs(rows, final=not _stop_requested)
    if text:
        print("\n" + text)
    print(f"\nwrote {OUT_DIR}/gap_test_results.csv and gap_test_results.txt")


if __name__ == "__main__":
    main()
