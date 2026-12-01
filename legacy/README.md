# legacy/

Superseded method versions, kept so the repo records what was tried and why it
was dropped. **Nothing here is on the current path** and nothing in the active
tree imports from this folder.

## The per-province-driver ("multivariate") design

* `run_gobi_multivariate.py`
* `build_cluster_multivariate_series.py`

Instead of collapsing a cluster's N provinces into one rain and one temp series,
this kept every province's rain/temp as its **own driver dimension**, giving
D = 2N drivers and 2^(2N) sign combinations.

**Why it was abandoned:** the combination count outruns the data. At N=3 there
are already 64 sign combos, at N=5 there are 1024. In practice the top-scoring
combos came back with R ~ 1e-5 — essentially no point pairs matched the sign
region, so S defaulted to its empty-region value of 1.0. Perfect scores off
zero evidence.

The idea of using every province's real values instead of an average was kept,
but moved to a design that holds D=2 and pools the *pairs* rather than
multiplying the *dimensions* — see `run_gobi_pooled.py` in the repo root.
