"""
Leave-one-out IAAFT surrogate test on final S(k).

For each region's single best cell (sign + lag with the highest final S(k)),
build three IAAFT nulls:
    both  - shuffle temperature AND rainfall   (joint: does the pair explain dengue?)
    rain  - shuffle rainfall only              (does rainfall contribute?)
    temp  - shuffle temperature only           (does temperature contribute?)

Cases are never shuffled. A null that piles up near the real value (near 1)
means that variable's timing did not matter -> not contributing.

Outputs one 3-panel figure per region + a printed summary table.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from surrogate_test2 import run_pipeline, DROP_COLS
from surrogate_iaaft import iaaft
from delay_utils import apply_raw_delay, DELAY_GRID

SIGN = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
N = 300
REGIONS = ["region_1", "region_CARAGA"]   # (+,-) and (+,+): different regulation types
COND = [("both", "Shuffle BOTH"), ("rain", "Shuffle RAIN only"), ("temp", "Shuffle TEMP only")]


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


def best_cell(df):
    best = (-9, None, None, None, None)
    for (tr, tt) in DELAY_GRID:
        d = apply_raw_delay(df, tr, tt)
        S, thr, names, pairs, _ = run_pipeline(d)
        pi = pidx(names, pairs)
        for s in range(4):
            if S[pi, s, -1] > best[0]:
                best = (S[pi, s, -1], (tr, tt), s, thr, pi)
    return best


def null_for(d, pi, s, mode, n=N):
    r0 = d["y2_RAINFALL"].values.copy()
    t0 = d["y1_TMEAN"].values.copy()
    out = np.zeros(n)
    for i in range(n):
        su = d.copy()
        if mode in ("both", "rain"):
            su["y2_RAINFALL"] = iaaft(r0)
        if mode in ("both", "temp"):
            su["y1_TMEAN"] = iaaft(t0)
        Sn, _, _, _, _ = run_pipeline(su)
        out[i] = Sn[pi, s, -1]
    return out


summary = []
for ri, reg in enumerate(REGIONS):
    np.random.seed(ri + 1)
    csv = f"Time_series/zz PHILIPPINES_regions/timeseries_{reg}.csv"
    df = pd.read_csv(csv).drop(columns=DROP_COLS, errors="ignore")
    real_sf, (tr, tt), s, thr, pi = best_cell(df)
    d = apply_raw_delay(df, tr, tt)
    print(f"\n{reg}: best cell {SIGN[s]}  tR={tr} tT={tt}  real final S(k) = {real_sf:+.3f}", flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    prow = {"region": reg, "type": SIGN[s], "lag": f"tR{tr}_tT{tt}", "real": real_sf}
    for col, (mode, label) in enumerate(COND):
        nl = null_for(d, pi, s, mode)
        p = (1 + np.sum(nl >= real_sf)) / (1 + N)
        near = float(np.mean(nl > 0.8))
        prow[f"p_{mode}"] = p
        prow[f"frac08_{mode}"] = near
        ax = axes[col]
        ax.hist(nl, bins=28, range=(-1, 1), density=True, color="steelblue",
                alpha=0.55, edgecolor="white", label="IAAFT null")
        if nl.std() > 1e-6:
            xs = np.linspace(-1, 1, 400)
            ax.plot(xs, gaussian_kde(nl, bw_method=0.25)(xs), color="steelblue", lw=1.8)
        ax.axvline(real_sf, color="crimson", lw=2.3, label=f"real = {real_sf:+.2f}")
        ax.set_xlim(-1, 1)
        ax.set_title(f"{label}\np = {p:.3f}", fontsize=12)
        ax.set_xlabel("final S(k)")
        if col == 0:
            ax.set_ylabel("density")
            ax.legend(fontsize=9, loc="upper left")
        print(f"   {mode:5s}  p={p:.3f}  frac>0.8={near:.2f}", flush=True)

    fig.suptitle(f"{reg}   regulation {SIGN[s]}   (τR={tr}, τT={tt})   "
                 f"leave-one-out IAAFT null of final S(k)", fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = f"figures/leaveoneout_{reg}_6_15.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"   SAVED {out}", flush=True)
    summary.append(prow)

print("\n================ SUMMARY ================", flush=True)
print(f"{'region':14s} {'type':6s} {'lag':9s} {'real':>6s} "
      f"{'p_both':>7s} {'p_rain':>7s} {'p_temp':>7s}", flush=True)
for r in summary:
    print(f"{r['region']:14s} {r['type']:6s} {r['lag']:9s} {r['real']:>6.2f} "
          f"{r['p_both']:>7.3f} {r['p_rain']:>7.3f} {r['p_temp']:>7.3f}", flush=True)
print("\nInterpretation: low p = shuffling that variable destroys the signal -> it contributes.", flush=True)
print("High p / null piled near the real value = that variable does NOT contribute.", flush=True)
