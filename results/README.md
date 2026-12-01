# results/

Derived output tables, committed so the findings can be read without the raw
data (which is not distributed - see `../DATA.md`). These are scores and
labels only; no file here contains a raw temperature, rainfall or case series.

Scripts write their output to `figures/`, which is gitignored. This folder is a
curated copy of the tables worth publishing.

## The headline tables

| file | what it is |
| ---- | ---------- |
| `province_results.csv` | per-province RDS and TRS for all four sign combinations, no lag search |
| `gobi_with_clusters_results.csv` | one row per tested unit, where a cluster is collapsed to one area-weighted composite series |
| `gobi_pooled_results_within.csv` | one row per cluster, pooled-evidence design, same-province pairs only - **the pooled result to read** |
| `gobi_pooled_results.csv` | same, but `--pairs all`; see the caveat below |
| `gobi_union_results.csv` | one row per cluster under the union-merge design |
| `gobi_surrogate_results.csv` | surrogate significance test on top of the composite-cluster runs |

`*_all_passing.csv` lists every (lag, sign) combination clearing the S(k)
threshold rather than just the best one. `*_map_data.csv` is one row per
province, ready to render a regulation-type map. `gobi_unclustered_comparison.csv`
sets each cluster's score against its individual members'.

## Caveat on `gobi_pooled_results.csv` (`--pairs all`)

The pooled design normalizes each province separately, which is correct for
pairs drawn from within one province but not for pairs drawn across two. On
these clusters roughly 30% of cross-province temperature pairs and 12% of
rainfall pairs carry a different sign under normalization than they do in the
real units, and about 81% of the `all` pair pool is cross-province.

So `--pairs within` (10/40 clusters passing) is the defensible pooled number,
and `--pairs all` (5/40) is diluted by sign-scrambled pairs. Five clusters flip
verdict between the two, all in that direction. Both are kept here for the
comparison.

Either way these counts are thresholded maxima over 64 lag x sign combinations
with no multiplicity correction and no surrogate test, so treat them as upper
bounds, not validated detections.
