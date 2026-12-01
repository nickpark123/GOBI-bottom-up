"""
Standardized/integrated RDS score for every Philippines province, swept across
all 16 (tau_R, tau_T) lag combos and all 4 regulation types (no pre-filter,
no significance test) - whichever regulation type gets the highest
standardized score IS the dominant type, per lag and overall per province.

For each (province, lag):
  1. run the real pipeline once -> get S_real(k) trajectories for all 4 signs
     at once (run_pipeline already returns all 4 in one call)
  2. generate N_SURR surrogates ONCE for this lag (shared across all 4 signs,
     since each surrogate run also returns all 4 sign trajectories at once)
  3. for each sign: standardize the real trajectory against the surrogate
     mean/std AT EACH k, then sum across k -> Z (the "standardized/integrated
     RDS score"). This already compares against the surrogate distribution,
     so there's no separate significance/p-value step - just take whichever
     sign has the highest Z as the dominant regulation type.

This also removes an old limitation: previously only combos that had already
cleared a S(k) > 0.85 endpoint-based pre-filter got tested at all, which could
hide combos with a mediocre final point but a strong sustained trajectory.
Here every lag x sign is computed directly, no pre-filter.

Writes into figures/philippines_standardized_rds/:
    standardized_rds_scores.csv     Z score for every province x lag x sign
    standardized_rds_summary.txt    per-province dominant type + lag
"""
import multiprocessing as mp
import os
import signal
import time

import numpy as np
import pandas as pd

from all_countries import get_province_df
from delay_utils import apply_raw_delay, DELAY_GRID
from surrogate_test2 import run_pipeline

DATA_CSV = "Time_series/Southeast Asia/PHILIPPINES/data.csv"
OUT_DIR = "figures/philippines_standardized_rds"
SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
N_SURR = 50
# spline always wins the 16-method interpolation search (same finding already
# hardcoded in scripts/surrogate_all_passing.py) - force it for the real run
# too, not just surrogates, to skip that ~15-candidate RMSE search entirely.
FORCE_METHOD = "spline"
N_WORKERS = max(1, os.cpu_count() - 1)

# Ctrl-C sets this flag instead of relying on KeyboardInterrupt to propagate
# through a busy multiprocessing pool (it can sit blocked in a C call for a
# while and not notice the signal promptly). The main loop checks this flag
# between lags, so a stop is picked up as soon as the current lag finishes.
_stop_requested = False


def _handle_sigint(signum, frame):
    global _stop_requested
    if _stop_requested:
        # second Ctrl-C: restore default handling so this one kills immediately
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        return
    _stop_requested = True
    print("\n\n[ctrl-c] finishing the current lag, then stopping and saving "
          "(press ctrl-c again to force quit immediately)...", flush=True)


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def _run_surrogate_task(args):
    """Runs in a worker process. Returns the surrogate's full (4, T) sign x k
    trajectory array - all 4 regulation types come out of one pipeline run."""
    d, method, pi, seed = args
    rng = np.random.RandomState(seed)
    su = d.copy()
    su["y2_RAINFALL"] = rng.permutation(su["y2_RAINFALL"].values)
    su["y1_TMEAN"] = rng.permutation(su["y1_TMEAN"].values)
    Sn, _, _, _, _, _ = run_pipeline(su, force_method=method, silent=True)
    return Sn[pi, :, :]  # shape (4 signs, T)


def standardized_scores(real_traj_4, surr_trajs_4):
    """real_traj_4: shape (4, T). surr_trajs_4: shape (N, 4, T).
    Returns Z: shape (4,) - the integrated standardized score per sign."""
    mean_k = surr_trajs_4.mean(axis=0)   # (4, T)
    std_k = surr_trajs_4.std(axis=0)     # (4, T)
    std_k = np.where(std_k == 0, 1e-9, std_k)
    z = (real_traj_4 - mean_k) / std_k   # (4, T)
    return z.sum(axis=1)                 # (4,)


def province_list():
    df = pd.read_csv(DATA_CSV, usecols=["province"])
    return sorted(df["province"].unique())


def run_one_lag(pool, base_df, tau_R, tau_T, lag_idx):
    d = apply_raw_delay(base_df, tau_R, tau_T)
    S_real, thres_S, names, pairs, _, method = run_pipeline(
        d, force_method=FORCE_METHOD, silent=True)
    pi = pidx(names, pairs)
    real_traj_4 = S_real[pi, :, :]  # (4, T)

    tasks = [(d, method, pi, lag_idx * 100_000 + i) for i in range(N_SURR)]
    # map_async().get(timeout=...) instead of plain pool.map(): a plain blocking
    # map() ignores Ctrl-C until the whole batch finishes (a known multiprocessing
    # quirk on macOS/fork) - polling with a timeout keeps SIGINT responsive.
    async_result = pool.map_async(_run_surrogate_task, tasks)
    surr_trajs_4 = np.array(async_result.get(timeout=3600))  # (N, 4, T)

    Z = standardized_scores(real_traj_4, surr_trajs_4)
    return Z


def save_outputs(rows, n_provinces_done, n_provinces_total, final):
    """Writes the CSV + summary from whatever rows exist so far. Called at
    checkpoints (after each province) and on Ctrl+C, not on every lag."""
    if not rows:
        return
    out = pd.DataFrame(rows)
    out.to_csv(f"{OUT_DIR}/standardized_rds_scores.csv", index=False)

    lines = []
    p = lines.append
    p("standardized/integrated RDS score - dominant regulation type per province")
    p("(no significance test - the score already standardizes against surrogates;")
    p(" dominant type = whichever sign has the highest integrated Z)")
    status = "FINAL" if final else f"CHECKPOINT ({n_provinces_done}/{n_provinces_total} provinces done)"
    p(f"status: {status}")
    p("")
    p(f"{'province':<45}{'best lag (tR,tT)':<18}{'dominant type':<15}{'Z':>10}")
    for province, g in out.groupby("province"):
        best = g.loc[g["Z_integrated"].idxmax()]
        p(f"{province:<45}({best.tau_R},{best.tau_T}){'':<12}"
          f"{best.sign:<15}{best.Z_integrated:>10.2f}")

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/standardized_rds_summary.txt", "w") as f:
        f.write(text + "\n")
    return text


def main():
    global _stop_requested
    signal.signal(signal.SIGINT, _handle_sigint)

    os.makedirs(OUT_DIR, exist_ok=True)
    provinces = province_list()
    n_provinces = len(provinces)
    n_lags = len(DELAY_GRID)
    total_units = n_provinces * n_lags * (N_SURR + 1)
    units_done = 0
    t_start = time.time()

    print(f"Philippines standardized RDS sweep: {n_provinces} provinces x "
          f"{n_lags} lags x 4 signs, N_surr={N_SURR}, workers={N_WORKERS}, "
          f"total units of work={total_units}\n", flush=True)
    print("(ctrl-c any time to stop - whatever's been computed so far gets saved, "
          "at the next lag boundary)\n", flush=True)

    rows = []
    provinces_done = 0
    with mp.get_context("fork").Pool(N_WORKERS) as pool:
        for prov_i, province in enumerate(provinces):
            if _stop_requested:
                break
            try:
                base_df = get_province_df(DATA_CSV, province)[0]
            except Exception as e:
                print(f"\n[province {prov_i+1}/{n_provinces}] {province}: "
                      f"SKIP ({e})", flush=True)
                continue
            print(f"\n[province {prov_i+1}/{n_provinces}] {province}", flush=True)

            for lag_i, (tau_R, tau_T) in enumerate(DELAY_GRID):
                try:
                    Z = run_one_lag(pool, base_df, tau_R, tau_T,
                                     prov_i * n_lags + lag_i)
                    for s, sign in enumerate(SIGN_LABELS):
                        rows.append({
                            "province": province, "tau_R": tau_R, "tau_T": tau_T,
                            "sign": sign, "Z_integrated": Z[s],
                        })
                except Exception as e:
                    print(f"  lag ({tau_R},{tau_T}) FAILED: {e}", flush=True)

                units_done += (N_SURR + 1)
                pct = 100 * units_done / total_units
                elapsed = time.time() - t_start
                eta = (elapsed / units_done * (total_units - units_done)) if units_done else 0
                print(f"\r  work done: {units_done}/{total_units} ({pct:5.1f}%)  "
                      f"elapsed {elapsed/60:.1f}m  eta {eta/60:.1f}m   ",
                      end="", flush=True)

                if _stop_requested:
                    break  # stop mid-province, right after the current lag finishes

            # checkpoint: save after every province (or partial province, if stopped)
            provinces_done += 1
            save_outputs(rows, provinces_done, n_provinces, final=False)

    print(f"\n\n{'stopped early' if _stop_requested else 'done'} after "
          f"{(time.time()-t_start)/60:.1f} minutes", flush=True)

    text = save_outputs(rows, provinces_done, n_provinces, final=not _stop_requested)
    if text:
        print("\n" + text)
    print(f"\nwrote {OUT_DIR}/standardized_rds_scores.csv and standardized_rds_summary.txt")


if __name__ == "__main__":
    main()
