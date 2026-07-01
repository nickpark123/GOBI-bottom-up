# GOBI bottom-up

Bottom-up GOBI on the epi time series. Basically: take a province's cases + temperature
+ rainfall, fit it, and use GOBI to see if climate is driving the rate of change of
cases. Score that over a sliding window (the S(k) curve), then check if the rise is
actually real vs surrogate/permutation nulls.

Rough flow for one province: interpolate the raw series onto a regular grid
(`interpolation_module`) → work out noise level and inference settings from the fit
(`options`) → run GOBI to get the regulation scores and the S(k) curve
(`general_inference`) → test whether the rise in S(k) is real against a surrogate null
(`surrogate_test2`). Everything else is either driving that loop over many
provinces/countries or plotting the results.

## Layout

Shared modules I import everywhere live at the root. Stuff you run lives in folders:

* `scripts/` — the analyses, one file per study/region. `preprocess_batch.py` is in here too.
* `plotting/` — figure scripts.
* `notebooks/GOBI_demo.ipynb` — walkthrough.
* `Time_series/` — raw data, not in git (too big).
* `figures/`, `inference_outputs/`, etc. — generated, also gitignored.

The library files at root:

* `general_inference.py` — the heart of it. This is the actual GOBI inference: given the
  fitted series it builds up the regulation score one time point at a time
  (`compute_RDS_bottomup`), which gives you both the final RDS score and the S(k) curve
  (how the score grows as you add data). Also does the sign-combination search, the
  total regulation score (TRS), and the heatmap/curve plots. `run_inference` is the entry
  point everything calls.
* `interpolation_module.py` — loads a province CSV and fits the raw, unevenly-sampled
  series onto a regular time grid. Tries a few methods (linear, spline, Fourier, Gaussian)
  and keeps whichever fits best by RMSE. `run` is the callable, output feeds `options`.
* `options.py` — estimates the noise level from the fit residuals and sets the inference
  knobs from it: max dimension D, the delta and surrogate p-value thresholds, etc. Writes
  the options file that `run_inference` reads.
* `delay_utils.py` — the lag machinery. `DELAY_GRID` is the 16 combinations of
  (τR, τT) with each lag 0–3 months, and `apply_raw_delay` shifts the rainfall/temperature
  columns by a given lag so you can test lagged climate effects.
* `segment_utils.py` — most province series have gaps. This splits a series wherever the
  gap is bigger than the threshold (8 months) and returns the best usable segment, as long
  as it clears the minimum length / total-cases cutoffs. `skip_reason` tells you why a
  province got dropped.
* `sk_lag_analysis.py` — runs the whole pipeline for a province across all 16 lag combos
  (and both signs), then keeps the best final RDS. This is where the per-country summary
  tables in `figures/sk_lag_summary/` come from.
* `surrogate_test2.py` — the surrogate significance test I use now. It finds where S(k)
  rises sharply (z-score on the jump in the curve), shuffles temperature and rainfall
  *within that window*, reruns the full pipeline `n_surr` times to build a null, and asks
  whether the observed rise could just be chance. `run` takes a region CSV plus the lags.
* `surrogate_iaaft.py` — a different surrogate test at the S(k) jump, using IAAFT
  surrogates. Asks two things: was the score already significant just before the jump, and
  does it become significant right at it.
* `synthetic_test.py` — synthetic-data sanity check comparing two nulls (AAFT vs plain
  shuffle) so we know the surrogate machinery behaves before trusting it on real data.
* `all_countries.py` — the "run everything" driver. Walks every country/province in
  `Time_series/`, builds each monthly series (`get_province_df`), runs the pipeline, and
  renders per-country and global summary tables.
* `merge_step.py`, `delta_test.py`, `surrogate_test.py` — pieces of the old pipeline (see
  below). `delta_test` greedily adds/removes interactions by the delta test, `merge_step`
  merges components and strips indirect edges, `surrogate_test` (v1) is the old
  bootstrap-null significance test.
* `philippines_regions_sk_lag.py` — runs the S(k) lag analysis per Philippines region;
  used by `scripts/philippines_compare.py`.

## Running it

```bash
pip install -e .
# or just: pip install -r requirements.txt
```

Run everything from the repo root — the scripts use relative paths (`Time_series/...`,
`figures/...`) and the imports only work if root is on the path.

```bash
python scripts/all_regions.py
python plotting/plot_network.py
```

Library files with a `__main__` you can run straight, e.g. `python sk_lag_analysis.py`.

## Two surrogate tests, heads up

`surrogate_test2.py` is the current one and what most scripts use. `scripts/run_pipeline.py`
is the old flow (`delta_test` → `merge_step` → `surrogate_test.py` v1, older file-path API).
Left it for reference but use `surrogate_test2` for anything new.
