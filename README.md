# GOBI bottom-up: climate regulation of dengue

Applies GOBI bottom-up regulation detection to monthly time series of temperature,
rainfall, and dengue cases, per province, across countries. For each province it
runs all sign × delay combinations and summarizes regulation by the **final S(k)**
(RDS) score, with IAAFT surrogate significance testing.

## Pipeline (core, imported by the runners; keep at repo root)
- `interpolation_module.py` — spline-upsample series 10×, normalize, estimate noise → threshold
- `options.py` — build candidate regulation functions
- `general_inference.py` — bottom-up RDS: incremental S(k) accumulation (the core algorithm)
- `delay_utils.py` — `DELAY_GRID` (16 lag combos) and `apply_raw_delay`
- `segment_utils.py`, `merge_step.py` — series assembly helpers
- `run_pipeline.py` — interpolation → options → inference for one series

## Data building
- `build_thailand_data.py`, `build_mexico_data.py` — assemble per-country `data.csv`
- `preprocess_batch.py` — batch interpolation/normalization

## Runners (analysis across provinces / delays)
- `all_countries.py` — full run, all countries, parallel over provinces
- `all_regions.py`, `all_regions_delays.py` — Philippines regions, with delay sweep
- `sk_lag_analysis.py`, `trs_lag_analysis.py` — per-province lag summaries
- `philippines_compare.py`, `philippines_regions_sk_lag.py`
- `year_range_analysis.py`, `gap_analysis.py`, `covid_peak_analysis.py`, `diagnostic.py`

## Significance testing
- `surrogate_iaaft.py` — IAAFT surrogate generator + jump-point test
- `surrogate_test.py`, `surrogate_test2.py` — permutation / windowed surrogate tests
- `delta_test.py`, `merge_step.py` — delta/bootstrap steps
- `leaveoneout_slide.py` — leave-one-out (shuffle both / rain / temp) figures
- `rds_at_delay.py` — RDS curve at the focus delay
- `benchmark_timing.py` — runtime benchmark (one province → full grid + surrogates)

## Plotting
- `plot_interpolation.py`, `plot_network.py`, `plot_sk_compressed.py`,
  `plot_surrogate_example.py`, `plot_window_steps.py`, `new_pairs_plot.py`

## Generated (git-ignored, reproducible)
`figures/`, `inference_outputs/`, `inference_outputs_delayed/`,
`interpolation_results/`, `processed_data/`, `surrogate_outputs/`, `delta_outputs/`

## Data (git-ignored, large)
`Time_series/` — raw per-country/region monthly series (Mexico "updated" is weekly)

## Notebooks
`notebooks/GOBI_demo.ipynb`
