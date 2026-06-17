"""
Plots original vs one sign-flip surrogate for TMEAN to illustrate
that the surrogate is realistic — only the direction of anomalies
within the detected window is flipped, everything else is unchanged.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

from delay_utils import apply_raw_delay

# ── Configuration ──────────────────────────────────────────────────────────
REGION_CSV = "Time_series/timeseries_region_5.csv"
TAU_R      = 0
TAU_T      = 0
Z_THRESH   = 2.0
BUFFER     = 3
DROP_COLS  = ["y3_RH"]
START_YEAR = 2014
# ───────────────────────────────────────────────────────────────────────────


def sign_flip(x):
    mean = x.mean()
    signs = np.random.choice([-1, 1], size=len(x))
    return mean + signs * np.abs(x - mean)


def detect_window(cases, z_thresh=2.0, buffer=3):
    z = (cases - cases.mean()) / cases.std()
    idx = np.where(np.abs(z) >= z_thresh)[0]
    if len(idx) == 0:
        return None, None
    return max(0, int(idx.min()) - buffer), min(len(cases), int(idx.max()) + buffer + 1)


def to_dates(series_len, offset):
    return [datetime(START_YEAR + (k + offset) // 12, (k + offset) % 12 + 1, 1)
            for k in range(series_len)]


def main():
    region = os.path.basename(REGION_CSV).replace(".csv", "")
    offset = max(TAU_R, TAU_T)

    df      = pd.read_csv(REGION_CSV).drop(columns=DROP_COLS)
    delayed = apply_raw_delay(df, TAU_R, TAU_T)

    tmean_orig = delayed["y1_TMEAN"].values.copy()
    cases      = delayed["y4_CASES"].values

    win_s, win_e = detect_window(cases, Z_THRESH, BUFFER)
    if win_s is None:
        print("No anomaly window detected.")
        return

    # Generate one surrogate
    np.random.seed(36)
    tmean_surr = tmean_orig.copy()
    tmean_surr[win_s:win_e] = sign_flip(tmean_orig[win_s:win_e])

    dates = to_dates(len(tmean_orig), offset)
    d_win_start = dates[win_s]
    d_win_end   = dates[min(win_e, len(dates) - 1)]

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(dates, tmean_orig, color="steelblue", linewidth=1.5,
            label="Original TMEAN")
    ax.plot(dates, tmean_surr, color="tomato", linewidth=1.5,
            linestyle="--", label="Surrogate TMEAN (sign-flipped in window)")

    ax.axvspan(d_win_start, d_win_end, alpha=0.12, color="orange",
               label="Window")

    ax.set_xlim(datetime(2017, 1, 1), datetime(2020, 1, 1))
    ax.set_ylabel("Temperature (TMEAN)")
    ax.set_xlabel("Time")
    ax.set_title(f"{region}: Original vs Sign-flip Surrogate Temperature")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)
    out = f"figures/{region}_surrogate_example.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
