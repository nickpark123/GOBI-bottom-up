# Data

The code in this repository was developed against monthly province-level
dengue case counts with matched temperature and rainfall series, which the
pipeline expects under `Time_series/<Region>/<COUNTRY>/data.csv`.

**That data is not included in this repository and is not available for
reuse.** It is not mine to redistribute. `Time_series/` is gitignored, and no
raw series values are committed anywhere in this repo.

This means the pipeline is **not runnable as cloned.** It is published so the
method and its implementation can be read and checked, not re-executed against
the original data.

## What you can still do

* Read the inference itself — `general_inference.py` is self-contained and
  takes plain arrays, so `compute_RDS_bottomup` can be exercised directly on
  any series you have.
* Run the synthetic checks, which generate their own data and need nothing
  external:

  ```bash
  python synthetic_test.py
  python scripts/synthetic_1d_regulation_test.py
  ```

## Input format, if you want to point the pipeline at your own data

`Time_series/<Region>/<COUNTRY>/data.csv`, one row per province-month. Only
these seven columns are read by any script:

| column        | meaning |
| ------------- | ------- |
| `country`     | country name, matching the directory name         |
| `province`    | administrative unit name                          |
| `year`        | integer year                                      |
| `month`       | integer month, 1-12                               |
| `date`        | month as `YYYY-MM-01`, consistent with `year`/`month` |
| `tmean`       | mean temperature, **Kelvin**                      |
| `total_prec`  | total precipitation, **metres**                   |
| `total_cases` | case count for that month                         |

The unit conversions happen inside the pipeline - `tmean - 273.15` to degrees
Celsius and `total_prec * 1000` to millimetres (see `get_province_df` in
`sk_lag_analysis.py`) - so supply the raw units above.

The original files carry further columns (`tmin`, `tmax`, `latitude`,
`longitude`, `population`, land-cover fractions, `GDP`). No script reads any
of them; they can be omitted.
