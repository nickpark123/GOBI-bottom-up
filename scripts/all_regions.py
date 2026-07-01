import os
import glob
import tempfile
import numpy as np
import itertools
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference

DROP_COLS  = ["y3_RH"]
START_YEAR = 2014
K_MIN      = 120
TYPE_SELF  = -1
MAX_D      = 2


def run_region(csv_path):
    region = os.path.basename(csv_path).replace(".csv", "")

    df = pd.read_csv(csv_path).drop(columns=DROP_COLS)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv = os.path.join(tmpdir, f"{region}.csv")
        df.to_csv(tmp_csv, index=False)

        interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
        options_file = run_options(interp_file, TYPE_SELF, max_D=MAX_D, out_dir=tmpdir)
        results_file = run_inference(options_file, D=2,
                                     out_dir=f"inference_outputs/{region}",
                                     plot=False, k_min=K_MIN)
        threshold = float(np.load(options_file, allow_pickle=True)["thres_S"])

    results   = np.load(results_file, allow_pickle=True)
    variables = results["var_names"].tolist()
    months    = results["t_fit"]
    warmup    = int(results["k_min"])
    T_interp  = len(months)

    dates = [datetime(START_YEAR + int(m - 1) // 12, (int(m - 1) % 12) + 1, 1)
             for m in months[warmup:]]

    cases_col = variables.index("y4_CASES")
    drivers   = {variables.index("y1_TMEAN"), variables.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(results["pairs"].tolist())
                     if t == cases_col and set(c) == drivers)

    S_list = results["S_total_list"]
    R_list = results["R_total_list"]

    # dominant sign: highest pct_above threshold
    pct_above = np.array([np.mean(S_list[pair_idx, s, :] > threshold) for s in range(4)])
    best_s    = int(np.argmax(pct_above))
    best_sign = "(" + ",".join("+" if s == 1 else "-" for s in list(itertools.product([1,-1], repeat=2))[best_s]) + ")"

    R_final       = float(R_list[pair_idx, best_s, -1])
    n_contributing = int(round(R_final * T_interp * (T_interp - 1)))
    total_possible = T_interp * (T_interp - 1)

    print(f"  dominant: {best_sign}  pct={pct_above[best_s]:.1%}  "
          f"pairs={n_contributing}/{total_possible} ({R_final:.1%})")

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(f"{region}: Bottom-up Regulation Scores: (TMEAN, RAINFALL) & CASES", fontsize=13)

    for idx, signs in enumerate(itertools.product([1, -1], repeat=2)):
        label = "(" + ",".join("+" if s == 1 else "-" for s in signs) + ")"
        ax.plot(dates, S_list[pair_idx][idx], label=label, linewidth=1.5)

    ax.axhline(threshold, color="black", linewidth=0.8, linestyle="--",
               label=f"threshold={threshold:.2f}")
    ax.axhline(0, color="grey", linewidth=0.5, linestyle=":")
    ax.set_ylabel("S (cumulative)")
    ax.set_xlabel("Time")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim(-1.05, 1.05)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    fig.autofmt_xdate()

    os.makedirs("figures/region_plots", exist_ok=True)
    out_fig = f"figures/region_plots/{region}_bottomup.png"
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved → {out_fig}")

    S_finals = [float(S_list[pair_idx, s, -1]) for s in range(4)]

    return {
        "region":         region,
        "best_sign":      best_sign,
        "pct_above":      pct_above[best_s],
        "n_contributing": n_contributing,
        "total_possible": total_possible,
        "R_final":        R_final,
        "S_finals":       S_finals,
        "threshold":      threshold,
    }


SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]


def make_summary_table(summary):
    # Sort by region number/name for consistent ordering
    def region_sort_key(r):
        label = r["region"].replace("timeseries_region_", "")
        try:
            return (0, int(label))
        except ValueError:
            return (1, label)

    summary = sorted(summary, key=region_sort_key)
    labels    = [r["region"].replace("timeseries_region_", "") for r in summary]
    data_vals = np.array([r["S_finals"] for r in summary])

    n_rows   = len(summary)
    fig_h    = 0.80 + n_rows * 0.30
    fig, ax  = plt.subplots(figsize=(9, fig_h))
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")

    col_labels = ["region"] + SIGN_LABELS
    table_data = [[lab] + [f"{v:.4f}" for v in row]
                  for lab, row in zip(labels, data_vals)]

    title_frac = min(0.12, 1.2 / fig_h)
    tbl = ax.table(cellText=table_data, colLabels=col_labels,
                   cellLoc="center", bbox=[0, 0, 1, 1 - title_frac])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.auto_set_column_width(list(range(len(col_labels))))

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#2c7bb6")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    thresholds = [r["threshold"] for r in summary]
    for i, row_vals in enumerate(data_vals):
        for j, val in enumerate(row_vals):
            passes = val > thresholds[i]
            tbl[i + 1, j + 1].set_facecolor("#aec6cf" if passes else "white")

    ax.set_title("(temp, rain) → dengue", fontsize=13, pad=4)

    os.makedirs("figures", exist_ok=True)
    out = "figures/regions_summary_table.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSummary table saved → {out}")


def main():
    csv_files = sorted(glob.glob("Time_series/zz PHILIPPINES_regions/timeseries_region_*.csv"))
    print(f"got {len(csv_files)} regions")
    summary = []
    for csv_path in csv_files:
        print(f"\n--- {os.path.basename(csv_path)} ---")
        try:
            r = run_region(csv_path)
            if r:
                summary.append(r)
        except Exception as e:
            print(f"!! failed: {e}")

    sign_order = {"(+,+)": 0, "(+,-)": 1, "(-,+)": 2, "(-,-)": 3}
    printed    = sorted(summary, key=lambda r: sign_order.get(r["best_sign"], 99))

    header  = f"{'Region':<35} {'Sign':>8} {'%Above':>8} {'Pairs%':>7}"
    divider = "-" * 62
    print("\n\ncontributing pairs by region")
    print(header)
    print(divider)
    current_sign = None
    for r in printed:
        if r["best_sign"] != current_sign:
            if current_sign is not None:
                print()
            current_sign = r["best_sign"]
        print(f"{r['region']:<35} {r['best_sign']:>8} {r['pct_above']:>7.1%} {r['R_final']:>7.1%}")

    if summary:
        make_summary_table(summary)


if __name__ == "__main__":
    main()
