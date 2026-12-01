# GOBI bottom-up

GOBI applied to dengue surveillance data, province by province. Each series is
monthly case counts with matched temperature and rainfall, and the question is
whether climate regulates the rate of change of cases rather than the case count
itself.

The score is accumulated one time point at a time instead of over a sliding
window. That gives the final regulation score and an S(k) curve in one pass, so
you can watch the score build up as data arrives. A rise in S(k) is then tested
against surrogate nulls to check it isn't an artifact of the series' own
structure.

The data isn't mine to redistribute, so it isn't here and the pipeline won't run
as cloned. See [DATA.md](DATA.md) for the input format and for the two synthetic
checks that do run without it. Output tables are in [results/](results/).

## The pipeline

For one province: `interpolation_module` fits the raw, unevenly sampled series
onto a regular grid, trying linear, spline, Fourier and Gaussian fits and keeping
whichever wins on RMSE. `options` reads the residuals of that fit to estimate a
noise level, and derives the inference settings from it. `general_inference` runs
GOBI over the fitted series and returns the regulation scores and the S(k) curve.
`surrogate_test2` then asks whether the rise in S(k) could have come from a null.

Everything else in the repo drives that loop across provinces and countries,
decides what the unit of analysis should be, or plots the output.

## Which version is current

There are several attempts at the same question sitting side by side. In each
group below, the last one is the one I use.

### Unit of analysis

A single province is usually too short and too noisy to say much, so provinces
with similar climate get grouped. How to combine them is the part that is still
open.

`sk_lag_analysis.py` is the baseline: one real province at a time, searched over
all 16 lag combinations. `run_gobi_with_clusters.py` collapses a cluster into a
single composite series, area-weighting rain and temperature and summing cases;
the drawback is that a province with a strong signal gets averaged down by its
weaker cluster-mates. `run_gobi_pooled.py` keeps every province's real values and
pools the pairwise comparisons instead, so the same two-driver question draws on
a larger pile of evidence without adding dimensions. Its `--pairs` flag matters
and there's a caveat about it in [results/README.md](results/README.md).
`run_gobi_union_merge.py` is the current design, merging at the level of the
sign-region grid rather than the series or the pair pool.

### Clustering

`scripts/climate_kmeans_clustering.py` clusters on raw climate,
`climate_kmeans_anomaly_clustering.py` on deseasonalized and standardized
anomalies, and `climate_kmeans_percountry_anomaly.py` does the same within
per-country windows. The last is current. Two helpers sit underneath:
`masked_kmeans.py` for distances over vectors with missing entries, and
`kmeans_k_selection.py` for the elbow and gap-statistic choice of k.

### Surrogate tests

`surrogate_test.py` is the original bootstrap null and is only reachable now
through the old `scripts/run_pipeline.py`. `surrogate_test2.py` replaced it and
is what most scripts call: it locates the jump in S(k) by z-score, shuffles rain
and temperature within that window, and reruns the whole pipeline to build a
null. `surrogate_iaaft.py` does the same at the jump using IAAFT surrogates, and
additionally asks whether the score was already significant just before it.

### Maps

`scripts/build_map_data.py` reduces a results table to one row per province and
`render_regulation_maps.py` draws it. `build_presig_map_data.py` is the
pre-significance variant. The `render_climate_*_map.py` scripts draw the
clustering itself, not the regulation result.

One trap worth knowing: `figures/regulation_maps/province_map.csv` applies the
stricter surrogate-validated rule, while the `status` and `color` columns in the
pooled map data are plain threshold rules. They are not interchangeable.

## Shared modules

These sit flat at the repo root because everything imports them. Most double as
scripts you can run directly, which is why the root is a mix rather than a clean
library directory.

`general_inference.py` is where the inference actually happens.
`compute_RDS_bottomup` adds one time point at a time and computes only the pairs
that are new at each step, which is what produces the final RDS and the S(k)
curve together. The sign-combination search, the total regulation score, and the
curve and heatmap plots are also here. `run_inference` is the entry point
everything calls.

`interpolation_module.py` handles fitting and min-max normalization; `run` is the
callable and its output feeds `options.py`, which estimates noise and sets the
max dimension D along with the delta and surrogate p-value thresholds.

`delay_utils.py` holds the lag machinery. `DELAY_GRID` is the 16 combinations of
(tauR, tauT) with each lag between 0 and 3 months, and `apply_raw_delay` shifts
the climate columns to test lagged effects.

`segment_utils.py` deals with gaps, which most province series have. It splits a
series at any gap longer than 8 months and returns the best usable segment if it
clears the minimum length and total-case cutoffs. `skip_reason` reports why a
province was dropped.

`all_countries.py` is the run-everything driver over every country and province
under `Time_series/`. `synthetic_test.py` is a sanity check on synthetic data
comparing an AAFT null against a plain shuffle, to confirm the surrogate
machinery behaves before trusting it on real series; it needs no external data.

`merge_step.py` and `delta_test.py` belong to the old `scripts/run_pipeline.py`
flow. `delta_test` greedily adds and removes interactions by the delta test and
`merge_step` merges components and strips indirect edges.
`philippines_regions_sk_lag.py` runs the lag analysis per region and is used by
`scripts/philippines_compare.py`.

## Layout

| path | contents |
| ---- | -------- |
| `*.py` | shared modules, most of which are also runnable directly |
| `run_gobi_*.py` | the cluster-unit designs, one file per design |
| `scripts/` | analyses by study and region, clustering, map building |
| `plotting/` | figure scripts |
| `slide_assets/` | figure generators for write-ups; their PNG output is gitignored |
| `notebooks/GOBI_demo.ipynb` | walkthrough |
| `legacy/` | superseded designs, kept for provenance; nothing imports them |
| `results/` | derived output tables |
| `Time_series/` | raw data, not in git and not redistributable |
| `figures/` | generated output, gitignored |

## Running it

```bash
pip install -e .          # or: pip install -r requirements.txt
```

Run from the repo root. The scripts use relative paths like `Time_series/...`
and `figures/...`, and the flat root imports only resolve with the root on the
path.

```bash
python synthetic_test.py                       # no data needed
python scripts/synthetic_1d_regulation_test.py # no data needed

python scripts/all_regions.py                  # needs Time_series/
python run_gobi_pooled.py --pairs within
```

A few of the library files have a `__main__` and can be run directly, for
instance `python sk_lag_analysis.py`.

## License

MIT, covering the code only. See [LICENSE](LICENSE). It grants no rights to the
data the code was developed against.
