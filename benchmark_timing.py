"""
Benchmark the GOBI S(k) framework timing.

Times one ~10-year province across all 16 delay combos, then scales to the full
run (all provinces) and to the surrogate significance test, serial vs parallel.

Usage:
    python benchmark_timing.py
Adjust N_PROVINCES / N_SURROGATES / N_CONDITIONS / N_WORKERS below to match your run.
"""
import os, io, time, contextlib, tempfile
import numpy as np
import pandas as pd

from surrogate_test2 import run_pipeline, DROP_COLS
from delay_utils import apply_raw_delay, DELAY_GRID

# ── Settings you can change ───────────────────────────────────────────────────
N_PROVINCES  = 430                      # how many provinces in the full run
N_SURROGATES = 500                      # surrogates per significance test
N_CONDITIONS = 3                        # leave-one-out: both / rain-only / temp-only
N_WORKERS    = max(1, os.cpu_count() - 1)
COMBINED_CSV = "Time_series/combined_data (1).csv"
COUNTRY, PROVINCE = "MALAYSIA", "MALAYSIA"   # a ~10-year (120-month) series


def silent(fn, *a, **k):
    """Run fn while swallowing its stdout (the pipeline is chatty)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def build_province_series():
    d = pd.read_csv(COMBINED_CSV, parse_dates=["date"])
    s = d[(d.country == COUNTRY) & (d.province == PROVINCE)].sort_values("date")
    return pd.DataFrame({
        "y1_TMEAN":    s.tmean.values,
        "y2_RAINFALL": s.total_prec.values,
        "y4_CASES":    s.total_cases.values,
    })


def main():
    ts = build_province_series()
    n_months = len(ts)
    n_delays = len(DELAY_GRID)
    print(f"Province: {COUNTRY}/{PROVINCE}  |  {n_months} months "
          f"(~{n_months/12:.0f} yrs)  |  {n_delays} delay combos  |  "
          f"{N_WORKERS} workers ({os.cpu_count()} cores)\n")

    # ── Time one province across all 16 delays ────────────────────────────────
    t0 = time.time()
    for (tr, tt) in DELAY_GRID:
        silent(run_pipeline, apply_raw_delay(ts, tr, tt))
    per_prov = time.time() - t0
    per_run  = per_prov / n_delays

    print(f"MEASURED: 1 province x {n_delays} delays = {per_prov:.2f} s "
          f"({per_run*1000:.0f} ms per single run)\n")

    # ── Main grid (no surrogates) ─────────────────────────────────────────────
    grid_serial = per_prov * N_PROVINCES
    grid_par    = grid_serial / N_WORKERS
    print("MAIN GRID  (all provinces x all delays)")
    print(f"  serial          : {grid_serial:8.0f} s = {grid_serial/60:6.1f} min")
    print(f"  / {N_WORKERS} workers     : {grid_par:8.0f} s = {grid_par/60:6.1f} min\n")

    # ── Significance testing (surrogates) ─────────────────────────────────────
    surr_per_prov = per_run * N_SURROGATES * N_CONDITIONS
    surr_serial   = surr_per_prov * N_PROVINCES
    surr_par      = surr_serial / N_WORKERS
    print(f"SIGNIFICANCE  ({N_SURROGATES} surrogates x {N_CONDITIONS} conditions, dominant cell)")
    print(f"  per province    : {surr_per_prov:8.0f} s = {surr_per_prov/60:6.1f} min")
    print(f"  serial          : {surr_serial:8.0f} s = {surr_serial/3600:6.1f} hr")
    print(f"  / {N_WORKERS} workers     : {surr_par:8.0f} s = {surr_par/3600:6.1f} hr")


if __name__ == "__main__":
    main()
