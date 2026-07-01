"""
RDS S(k) plot at the focus delay (the cell used in the leave-one-out surrogate test).
Shows all four regulation-type curves at that delay, dominant one highlighted.
"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
from surrogate_test2 import run_pipeline, DROP_COLS, K_MIN
from delay_utils import apply_raw_delay

SIGN = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
START_YEAR = 2014

# region -> (best sign index by final S(k), tau_R, tau_T)
FOCUS = {
    "region_1":      (1, 3, 2),   # (+,-)
    "region_CARAGA": (0, 0, 0),   # (+,+)
}


def pidx(names, pairs):
    cc = names.index("y4_CASES")
    drv = {names.index("y1_TMEAN"), names.index("y2_RAINFALL")}
    return next(i for i, (a, b) in enumerate(pairs) if b == cc and set(a) == drv)


for reg, (best_s, tr, tt) in FOCUS.items():
    csv = f"Time_series/zz PHILIPPINES_regions/timeseries_{reg}.csv"
    df = pd.read_csv(csv).drop(columns=DROP_COLS, errors="ignore")
    d = apply_raw_delay(df, tr, tt)
    S, thr, names, pairs, t_fit, _ = run_pipeline(d)
    pi = pidx(names, pairs)

    months = t_fit[K_MIN:]
    offset = max(tr, tt)
    dates = [datetime(START_YEAR + (int(m - 1) + offset) // 12,
                      ((int(m - 1) + offset) % 12) + 1, 1) for m in months]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    for s in range(4):
        ax.plot(dates, S[pi, s, :], color=COLORS[s], lw=1.5, label=SIGN[s])
    ax.axhline(thr, color="black", lw=0.9, ls="--", label=f"threshold={thr:.2f}")
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    ax.set_ylim(-1.05, 1.05)
    ax.set_ylabel("S (cumulative)")
    ax.set_xlabel("Time")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(fontsize=9, loc="lower right")
    fig.suptitle(f"timeseries_{reg}: Bottom-up Regulation Scores "
                 f"(τR={tr}, τT={tt}): (TMEAN, RAINFALL) & CASES", fontsize=12)
    fig.autofmt_xdate()
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = f"slides_6_15/{reg}/{reg}_rds_at_delay.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("SAVED", out, flush=True)
