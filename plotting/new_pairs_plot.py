import os
import sys
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

from general_inference import compute_RDS_general
from interpolation_module import run as run_interpolation

CSV_PATH      = sys.argv[1] if len(sys.argv) > 1 else "Time_series/timeseries_region_5.csv"
DROP_COLS     = ["y3_RH"]
TYPE_SELF     = -1
SIGN_IDX      = 0        # (+,+)
START_YEAR    = 2014
TIME_INTERVAL = 0.1
BURN_IN_MONTHS = 12


def idx_to_date(k_interp, t_fit):
    m = t_fit[k_interp] - 1
    return datetime(START_YEAR + int(m) // 12, int(m) % 12 + 1, 1)


def main():
    region = os.path.basename(CSV_PATH).replace(".csv", "")
    df    = pd.read_csv(CSV_PATH).drop(columns=DROP_COLS)
    cases = df["y4_CASES"].values

    print(f"Interpolating data for {region}...")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv     = os.path.join(tmpdir, f"{region}.csv")
        df.to_csv(tmp_csv, index=False)
        interp_file = run_interpolation(tmp_csv, TIME_INTERVAL, out_dir=tmpdir)
        interp      = np.load(interp_file, allow_pickle=True)
        y_norm      = interp["y_norm"]
        t_fit       = interp["t_fit"]

    T        = len(t_fit)
    dates    = [idx_to_date(k, t_fit) for k in range(T)]
    raw_dates = [datetime(START_YEAR + i // 12, i % 12 + 1, 1)
                 for i in range(len(cases))]

    # map each raw month to its nearest interpolated index
    raw_to_interp = {i: int(np.argmin(np.abs(t_fit - (i + 1))))
                     for i in range(len(cases))}

    print("Computing T×T RDS score matrix (this may take a while)...")
    score_list = compute_RDS_general([y_norm[:, 0], y_norm[:, 1]],
                                     y_norm[:, 2], dt=TIME_INTERVAL,
                                     type_self=TYPE_SELF)
    mat = score_list[:, :, SIGN_IDX]   # (T, T)

    steps_per_month = int(round(1.0 / TIME_INTERVAL))
    smooth_window   = 3 * steps_per_month

    S_curve     = np.full(T, np.nan)
    sum_pos_acc = 0.0
    sum_neg_acc = 0.0

    for k in range(1, T):
        new_scores = np.concatenate([mat[k, :k], mat[:k, k]])
        nonzero    = new_scores[new_scores != 0]
        if len(nonzero) > 0:
            sum_pos_acc += nonzero[nonzero > 0].sum()
            sum_neg_acc += nonzero[nonzero < 0].sum()
        denom      = abs(sum_pos_acc) + abs(sum_neg_acc)
        S_curve[k] = (sum_pos_acc + sum_neg_acc) / denom if denom > 0 else 0.0

    # count of positive and negative new pairs per raw month (for (+,+) only)
    pos_counts  = np.zeros(len(cases))
    neg_counts  = np.zeros(len(cases))
    geom_counts = np.zeros(len(cases))
    dS_per_month = np.zeros(len(cases))   # score-weighted S(k) change per month
    for raw_i in range(len(cases)):
        k_start = raw_to_interp[raw_i]
        k_end   = raw_to_interp[raw_i + 1] if raw_i + 1 < len(cases) else T
        geom_counts[raw_i] = 2.0 * raw_to_interp[raw_i] * steps_per_month
        for k in range(k_start, k_end):
            new_scores = np.concatenate([mat[k, :k], mat[:k, k]])
            pos_counts[raw_i] += np.sum(new_scores > 0)
            neg_counts[raw_i] += np.sum(new_scores < 0)
        if k_end > k_start and not np.isnan(S_curve[k_end - 1]) and not np.isnan(S_curve[k_start]):
            dS_per_month[raw_i] = S_curve[k_end - 1] - S_curve[k_start]


    kernel       = np.ones(smooth_window) / smooth_window
    dS           = np.diff(np.nan_to_num(S_curve))
    dS_smooth    = np.convolve(dS, kernel, mode='same')
    search_start = 3 * 12 * steps_per_month

    peak_k   = int(np.argmax(dS_smooth[search_start:])) + search_start  # steepest point
    peak_dS  = dS_smooth[peak_k]

    # rise start: first point before peak where slope exceeds 20% of peak slope
    rise_start_k = peak_k
    for k in range(peak_k, search_start, -1):
        if dS_smooth[k] < 0.2 * peak_dS:
            rise_start_k = k
            break

    rise_dates = [dates[rise_start_k + steps_per_month], dates[peak_k - steps_per_month]]
    rise_labels = ["rise begins", "steepest"]

    plot_start_k   = BURN_IN_MONTHS * steps_per_month
    plot_dates     = dates[plot_start_k:]
    plot_S         = S_curve[plot_start_k:]
    plot_raw_dates = raw_dates[BURN_IN_MONTHS:]
    rainfall       = df["y2_RAINFALL"].values[BURN_IN_MONTHS:]
    temperature    = df["y1_TMEAN"].values[BURN_IN_MONTHS:]
    plot_cases     = cases[BURN_IN_MONTHS:]
    plot_pos       = pos_counts[BURN_IN_MONTHS:]
    plot_neg       = neg_counts[BURN_IN_MONTHS:]
    plot_geom      = geom_counts[BURN_IN_MONTHS:]
    plot_dS        = dS_per_month[BURN_IN_MONTHS:]
    f_interp    = np.gradient(y_norm[:, 2], TIME_INTERVAL)
    cases_accel = np.array([
        f_interp[raw_to_interp[i]:
                 (raw_to_interp[i + 1] if i + 1 < len(cases) else T)].mean()
        for i in range(len(cases))
    ])
    plot_accel  = cases_accel[BURN_IN_MONTHS:]

    # plot
    cum_pos = np.cumsum(plot_pos)
    cum_neg = np.cumsum(plot_neg)

    fig, axes = plt.subplots(8, 1, figsize=(12, 24), sharex=True)

    # Panel 1: rainfall
    ax = axes[0]
    ax.bar(plot_raw_dates, rainfall, width=20, color="cornflowerblue", alpha=0.7, label="Rainfall")
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("Rainfall (mm)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 2: temperature
    ax = axes[1]
    ax.plot(plot_raw_dates, temperature, color="darkorange", linewidth=1.4, label="Temperature")
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("Temperature (°C)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 3: dengue cases
    ax = axes[2]
    ax.bar(plot_raw_dates, plot_cases, width=20, color="steelblue", alpha=0.7, label="Cases")
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("Dengue cases")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 4: S(k)
    ax = axes[3]
    for d, lbl in zip(rise_dates, rise_labels):
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--",
                   label=f"{lbl} ({d:%Y-%m})", zorder=1)
    ax.plot(plot_dates, plot_S, color="black", linewidth=1.2, zorder=2)
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":", zorder=1)
    ax.set_ylabel("S(k)")
    ax.set_ylim(-1.05, 1.05)
    ax.legend(fontsize=8, loc="upper left")

    # Panel 5: new pair counts
    ax = axes[4]
    ax.bar(plot_raw_dates, plot_pos, width=20, color="seagreen", alpha=0.8, label="Positive pairs")
    ax.bar(plot_raw_dates, plot_neg, width=20, color="tomato",   alpha=0.8, label="Negative pairs",
           bottom=plot_pos)
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("New pair count")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 6: cumulative pair counts
    ax = axes[5]
    ax.bar(plot_raw_dates, cum_pos, width=20, color="seagreen", alpha=0.8, label="Cumulative positive")
    ax.bar(plot_raw_dates, cum_neg, width=20, color="tomato",   alpha=0.8, label="Cumulative negative",
           bottom=cum_pos)
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("Cumulative pair count")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 7: dengue acceleration (Ḋ)
    ax = axes[6]
    ax.plot(plot_raw_dates, plot_accel, color="purple", linewidth=1.4, label="Ḋ (case acceleration)")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("Ḋ (cases/month²)")
    ax.legend(fontsize=8, loc="upper left")

    # Panel 8: dS per month — score-weighted S(k) change, shows which months actually move the needle
    ax = axes[7]
    colors = ["seagreen" if v >= 0 else "tomato" for v in plot_dS]
    ax.bar(plot_raw_dates, plot_dS, width=20, color=colors, alpha=0.8, label="ΔS per month")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")
    for d in rise_dates:
        ax.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax.set_ylabel("ΔS per month")
    ax.set_xlabel("Time")
    ax.legend(fontsize=8, loc="upper left")

    for ax in [axes[3], axes[4], axes[5], axes[6], axes[7]]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    fig.canvas.draw()
    for ax in [axes[3], axes[4], axes[5], axes[6], axes[7]]:
        for label in ax.get_xticklabels():
            label.set_visible(True)
            label.set_rotation(45)
            label.set_ha("right")

    plt.tight_layout()
    os.makedirs("figures/region_plots", exist_ok=True)
    out = f"figures/region_plots/{region}_new_pairs_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out}")

    # --- Figure 2: pairs added + cumulative side by side, shared y scale ---
    y_max = max(plot_geom.max(), (cum_pos + cum_neg).max())

    fig2, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(16, 5), sharey=True)

    ax_left.bar(plot_raw_dates, plot_geom, width=20, color="grey", alpha=0.7, label="Total new pairs")
    for d in rise_dates:
        ax_left.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax_left.set_ylabel("Pair count")
    ax_left.set_xlabel("Time")
    ax_left.set_title("Pairs added per month")
    ax_left.set_ylim(0, y_max * 1.05)
    ax_left.legend(fontsize=8, loc="upper left")

    ax_right.bar(plot_raw_dates, cum_pos, width=20, color="seagreen", alpha=0.8, label="Cumulative positive")
    ax_right.bar(plot_raw_dates, cum_neg, width=20, color="tomato", alpha=0.8, label="Cumulative negative",
                 bottom=cum_pos)
    for d in rise_dates:
        ax_right.axvline(d, color="crimson", linewidth=1.8, linestyle="--")
    ax_right.set_xlabel("Time")
    ax_right.set_title("Cumulative (+,+) pair count")
    ax_right.legend(fontsize=8, loc="upper left")

    for ax in [ax_left, ax_right]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    fig2.canvas.draw()
    for ax in [ax_left, ax_right]:
        for label in ax.get_xticklabels():
            label.set_rotation(45)
            label.set_ha("right")

    fig2.tight_layout()
    out2 = f"figures/region_plots/{region}_pair_growth.png"
    fig2.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved → {out2}")


if __name__ == "__main__":
    main()
