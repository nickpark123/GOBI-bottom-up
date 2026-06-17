import os, tempfile
import numpy as np
import pandas as pd
from datetime import datetime
from interpolation_module import run as run_interpolation
from general_inference import compute_RDS_general

CSV_PATH      = "Time_series/timeseries_region_5.csv"
DROP_COLS     = ["y3_RH"]
TYPE_SELF     = -1
SIGN_IDX      = 0
START_YEAR    = 2014
TIME_INTERVAL = 0.1

df    = pd.read_csv(CSV_PATH).drop(columns=DROP_COLS)
cases = df["y4_CASES"].values
rain  = df["y2_RAINFALL"].values
temp  = df["y1_TMEAN"].values

with tempfile.TemporaryDirectory() as tmpdir:
    tmp_csv = os.path.join(tmpdir, "r.csv")
    df.to_csv(tmp_csv, index=False)
    interp_file = run_interpolation(tmp_csv, TIME_INTERVAL, out_dir=tmpdir)
    interp = np.load(interp_file, allow_pickle=True)
    y_norm = interp["y_norm"]
    t_fit  = interp["t_fit"]

T = len(t_fit)

def idx_to_date(k):
    m = t_fit[k] - 1
    return datetime(START_YEAR + int(m)//12, int(m)%12+1, 1)

raw_to_interp = {}
for i in range(len(cases)):
    raw_to_interp[i] = int(np.argmin(np.abs(t_fit - (i + 1))))

print("Computing score matrix...")
score_list = compute_RDS_general([y_norm[:,0], y_norm[:,1]], y_norm[:,2],
                                  dt=TIME_INTERVAL, type_self=TYPE_SELF)
mat = score_list[:,:,SIGN_IDX]

# --- S(k) per month ---
print("\n--- S(k) per month from mid-2017 onward ---")
print(f"{'Month':<10} {'Cases':>6} {'Rain':>7} {'S(k)':>8} {'dS':>10} {'month_net':>13}")
sum_pos = 0.0
sum_neg = 0.0
S_prev  = 0.0

for raw_i in range(len(cases)):
    k_start = raw_to_interp[raw_i-1]+1 if raw_i > 0 else 0
    k_end   = raw_to_interp[raw_i]+1
    month_net = 0.0
    for k in range(k_start, k_end):
        new_scores = np.concatenate([mat[k,:k], mat[:k,k]])
        nonzero    = new_scores[new_scores != 0]
        if len(nonzero) > 0:
            pos = nonzero[nonzero > 0].sum()
            neg = nonzero[nonzero < 0].sum()
            sum_pos   += pos
            sum_neg   += neg
            month_net += pos + neg
    denom = abs(sum_pos) + abs(sum_neg)
    S_k   = (sum_pos + sum_neg) / denom if denom > 0 else 0.0
    dS    = S_k - S_prev
    date  = datetime(START_YEAR + raw_i//12, raw_i%12+1, 1)
    if raw_i >= 40:
        print(f"{date:%Y-%m}    {cases[raw_i]:5.0f}  {rain[raw_i]:7.1f}  {S_k:+.4f}  {dS:+.8f}  {month_net:+.10f}")
    S_prev = S_k

# --- Top 20 pairs driving S(k) during the rise window (months 44-51 = Aug2017-Feb2018) ---
print("\n--- Top 20 positive pairs added during Aug2017-Feb2018 ---")
print(f"{'k date':<10} {'j date':<10} {'score':>12}  k: cases/temp/rain  j: cases/temp/rain")

rise_start = raw_to_interp[43]  # Aug 2017
rise_end   = raw_to_interp[50]  # Feb 2018

all_pairs = []
for k in range(rise_start, rise_end+1):
    # forward pairs: (k, j) for j < k
    for j in range(k):
        s = mat[k, j]
        if s != 0:
            all_pairs.append((s, k, j))
    # backward pairs: (j, k) stored in mat[j, k] but added at step k
    for j in range(k):
        s = mat[j, k]
        if s != 0:
            all_pairs.append((s, k, j, 'back'))

# sort by score descending
all_pairs_fwd = [(s,k,j) for s,k,j in [p[:3] for p in all_pairs]]
all_pairs_fwd.sort(key=lambda x: x[0], reverse=True)

for s, k, j in all_pairs_fwd[:20]:
    kd = idx_to_date(k)
    jd = idx_to_date(j)
    # get raw index for k and j
    k_raw = int(np.argmin(np.abs(np.arange(1, len(cases)+1) - t_fit[k])))
    j_raw = int(np.argmin(np.abs(np.arange(1, len(cases)+1) - t_fit[j])))
    print(f"{kd:%Y-%m}    {jd:%Y-%m}    {s:+.8f}   "
          f"k:[{cases[k_raw]:.0f}/{temp[k_raw]:.1f}/{rain[k_raw]:.0f}]  "
          f"j:[{cases[j_raw]:.0f}/{temp[j_raw]:.1f}/{rain[j_raw]:.0f}]")

# --- Top 20 negative pairs in same window ---
print("\n--- Top 20 negative pairs added during Aug2017-Feb2018 ---")
all_pairs_fwd.sort(key=lambda x: x[0])
for s, k, j in all_pairs_fwd[:20]:
    kd = idx_to_date(k)
    jd = idx_to_date(j)
    k_raw = int(np.argmin(np.abs(np.arange(1, len(cases)+1) - t_fit[k])))
    j_raw = int(np.argmin(np.abs(np.arange(1, len(cases)+1) - t_fit[j])))
    print(f"{kd:%Y-%m}    {jd:%Y-%m}    {s:+.8f}   "
          f"k:[{cases[k_raw]:.0f}/{temp[k_raw]:.1f}/{rain[k_raw]:.0f}]  "
          f"j:[{cases[j_raw]:.0f}/{temp[j_raw]:.1f}/{rain[j_raw]:.0f}]")
