"""
Bottom-up regulation analysis for all countries in Time_series/.

Analysis unit is the province:
  - Single-province countries  → 1 plot
  - Multi-province countries   → 1 plot per province, all saved in the country folder

Summary table: one row per country, values are the mean final S across provinces.

Run from the GOBI_bottom_up project root.
"""
import os
import glob
import tempfile
import itertools
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from segment_utils import best_segment, skip_reason
from datetime import datetime

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference

TS_ROOT          = "Time_series"
K_MIN            = 120
TYPE_SELF        = -1
MAX_D            = 2
MIN_TOTAL_CASES  = 50    # skip provinces with fewer total cases across all years
MIN_MONTHS       = 24    # skip provinces with fewer than 24 months of data (2 years)

SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]


def get_province_df(csv_path, province):
    """Return a pipeline-ready DataFrame for one province."""
    df  = pd.read_csv(csv_path)
    raw = df[df["province"] == province].copy()
    p   = best_segment(raw)
    if p is None:
        raise ValueError(f"No qualifying segment for {province}")

    p["y1_TMEAN"]    = p["tmean"]      - 273.15
    p["y2_RAINFALL"] = p["total_prec"] * 1000.0
    p["y4_CASES"]    = p["total_cases"]

    p["_date"] = pd.to_datetime({"year": p["year"], "month": p["month"], "day": 1})
    full_idx   = pd.date_range(p["_date"].min(), p["_date"].max(), freq="MS")
    p = (p.set_index("_date")
          .reindex(full_idx)[["y1_TMEAN", "y2_RAINFALL", "y4_CASES"]]
          .interpolate()
          .reset_index(drop=True))

    start_year  = int(full_idx[0].year)
    start_month = int(full_idx[0].month)
    return p, start_year, start_month


def t_to_date(t_fit_val, start_year, start_month):
    elapsed   = int(round(t_fit_val - 1))
    abs_month = start_year * 12 + (start_month - 1) + elapsed
    return datetime(abs_month // 12, abs_month % 12 + 1, 1)


def run_province(args):
    csv_path, region, country, province = args

    pipeline_df, start_year, start_month = get_province_df(csv_path, province)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_csv      = os.path.join(tmpdir, "prov.csv")
        pipeline_df.to_csv(tmp_csv, index=False)
        interp_file  = run_interpolation(tmp_csv, 0.1, out_dir=tmpdir)
        options_file = run_options(interp_file, TYPE_SELF, max_D=MAX_D, out_dir=tmpdir)
        inf_dir      = os.path.join(tmpdir, "inf")
        results_file = run_inference(options_file, D=2, out_dir=inf_dir,
                                     plot=False, k_min=K_MIN)
        opts          = np.load(options_file, allow_pickle=True)
        threshold     = float(opts["thres_S"])
        trs_threshold = max(0.0, float(opts["thres_TRS"]))
        res       = np.load(results_file, allow_pickle=True)
        S_list    = res["S_total_list"].copy()
        t_fit     = res["t_fit"].copy()
        var_names = res["var_names"].tolist()  
        pairs     = res["pairs"].tolist()

    cases_col = var_names.index("y4_CASES")
    drivers   = {var_names.index("y1_TMEAN"), var_names.index("y2_RAINFALL")}
    pair_idx  = next(i for i, (c, t) in enumerate(pairs)
                     if t == cases_col and set(c) == drivers)

    warmup = K_MIN
    dates  = [t_to_date(m, start_year, start_month) for m in t_fit[warmup:]]

    pct_above = np.array([np.mean(S_list[pair_idx, s, :] > threshold) for s in range(4)])
    best_s    = int(np.argmax(pct_above))
    S_finals  = [float(S_list[pair_idx, s, -1]) for s in range(4)]

    M      = S_list[pair_idx, 0, :].shape[0]
    k_vals = np.arange(K_MIN, K_MIN + M, dtype=float)
    trs_scores = [float(np.dot(k_vals, S_list[pair_idx, s, :]) / k_vals.sum())
                  for s in range(4)]

    # ── Plot ─────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle(f"{country.replace('_', ' ').title()}: "
                 f"{province.replace('_', ' ').title()}\n"
                 f"Bottom-up Regulation Scores (TMEAN, RAINFALL) -> CASES", fontsize=11)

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
    plt.tight_layout()

    safe_prov  = province.replace(" ", "_").replace("/", "-")
    prov_dir   = os.path.join(os.path.dirname(csv_path), "provinces")
    os.makedirs(prov_dir, exist_ok=True)
    out_fig    = os.path.join(prov_dir, f"{safe_prov}_bottomup.png")
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return {
        "country":       country,
        "region":        region,
        "province":      province,
        "S_finals":      S_finals,
        "trs_scores":    trs_scores,
        "threshold":     threshold,
        "trs_threshold": trs_threshold,
        "best_sign":     SIGN_LABELS[best_s],
        "pct_above":     float(pct_above[best_s]),
    }


def run_province_safe(args):
    csv_path, region, country, province = args
    try:
        r = run_province(args)
        print(f"  done  {region}/{country}/{province}  "
              f"dominant={r['best_sign']}  pct={r['pct_above']:.1%}")
        return r
    except Exception as e:
        print(f"  fail  {region}/{country}/{province}: {e}")
        return None


def _render_table(labels, data_vals, row_header, title, out_path, thresholds=None):
    """Shared table rendering: rows × 4 sign columns, blue highlight on cells above threshold."""
    n_rows    = len(labels)
    row_h_in  = 0.30          # inches per data row
    header_h  = 0.80          # inches for title + header row
    fig_h     = header_h + n_rows * row_h_in

    fig, ax = plt.subplots(figsize=(9, fig_h))
    ax.set_position([0, 0, 1, 1])   # axes fills entire figure
    ax.axis("off")

    col_labels = [row_header] + SIGN_LABELS
    table_data = [[lab] + [f"{v:.4f}" for v in row]
                  for lab, row in zip(labels, data_vals)]

    # bbox fills axes, leaving a small top margin for the title
    title_frac = min(0.12, 1.2 / fig_h)
    tbl = ax.table(cellText=table_data, colLabels=col_labels,
                   cellLoc="center",
                   bbox=[0, 0, 1, 1 - title_frac])

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(col_labels))))

    cell_h = (1 - title_frac) / (n_rows + 1)
    for cell in tbl.get_celld().values():
        cell.set_height(cell_h)

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#2c7bb6")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    for i, row_vals in enumerate(data_vals):
        thresh = thresholds[i] if thresholds is not None else None
        for j, val in enumerate(row_vals):
            passes = (thresh is not None and val > thresh)
            tbl[i + 1, j + 1].set_facecolor("#aec6cf" if passes else "white")

    ax.set_title(title, fontsize=10, pad=4)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  table → {out_path}")


def make_country_tables(results):
    """One table per country saved in its data folder — rows are provinces."""
    by_country = {}
    for r in results:
        key = (r["region"], r["country"])
        by_country.setdefault(key, []).append(r)

    for (region, country), prov_results in sorted(by_country.items()):
        prov_results = sorted(prov_results, key=lambda r: r["province"])
        labels      = [r["province"].title() for r in prov_results]
        data_vals   = np.array([r["S_finals"]  for r in prov_results])
        thresholds  = [r["threshold"]           for r in prov_results]
        csv_dir     = os.path.join(TS_ROOT, region, country)
        out_path    = os.path.join(csv_dir, f"{country}_summary_table.png")
        title       = (f"{country.replace('_', ' ').title()}\n"
                       f"(Temp, Rain) → Dengue: Final RDS Score by Province")
        _render_table(labels, data_vals, "Province", title, out_path,
                      thresholds=thresholds)


def make_trs_country_tables(results):
    """One TRS summary table per country saved to figures/trs_summary/ — rows are provinces."""
    os.makedirs("figures/trs_summary", exist_ok=True)
    by_country = {}
    for r in results:
        key = (r["region"], r["country"])
        by_country.setdefault(key, []).append(r)

    for (region, country), prov_results in sorted(by_country.items()):
        prov_results = sorted(prov_results, key=lambda r: r["province"])
        labels     = [r["province"].title() for r in prov_results]
        data_vals  = np.array([r["trs_scores"]    for r in prov_results])
        thresholds = [r["trs_threshold"]           for r in prov_results]
        out_path   = os.path.join("figures/trs_summary", f"{country}_trs_table.png")
        title      = (f"{country.replace('_', ' ').title()}\n"
                      f"(Temp, Rain) → Dengue: TRS Weighted Score by Province")
        _render_table(labels, data_vals, "Province", title, out_path,
                      thresholds=thresholds)


def make_global_summary_table(results):
    """One table saved to figures/ — rows are countries.
    Each cell = number of provinces where that sign's final S exceeds threshold.
    """
    by_country = {}
    for r in results:
        key = (r["region"], r["country"])
        by_country.setdefault(key, []).append(r)

    labels     = []
    table_data = []
    passing    = []   # bool mask for highlighting (count > 0)

    for (region, country), prov_list in sorted(by_country.items()):
        n = len(prov_list)
        counts = []
        passes = []
        for s in range(4):
            c = sum(1 for r in prov_list if r["S_finals"][s] > r["threshold"])
            counts.append(f"{c}/{n}")
            passes.append(c > 0)
        labels.append(country.replace("_", " ").title())
        table_data.append(counts)
        passing.append(passes)

    n_rows   = len(labels)
    fig_h    = 0.80 + n_rows * 0.30
    fig, ax  = plt.subplots(figsize=(9, fig_h))
    ax.set_position([0, 0, 1, 1])
    ax.axis("off")

    col_labels   = ["Country"] + SIGN_LABELS
    full_table   = [[lab] + row for lab, row in zip(labels, table_data)]
    title_frac   = min(0.12, 1.2 / fig_h)

    tbl = ax.table(cellText=full_table, colLabels=col_labels,
                   cellLoc="center", bbox=[0, 0, 1, 1 - title_frac])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(col_labels))))

    cell_h = (1 - title_frac) / (n_rows + 1)
    for cell in tbl.get_celld().values():
        cell.set_height(cell_h)

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#2c7bb6")
        tbl[0, j].set_text_props(color="white", fontweight="bold")

    for i, row_passes in enumerate(passing):
        for j, passes in enumerate(row_passes):
            tbl[i + 1, j + 1].set_facecolor("#aec6cf" if passes else "white")

    ax.set_title("(Temp, Rain) → Dengue: Provinces passing threshold by sign",
                 fontsize=10, pad=4)
    os.makedirs("figures", exist_ok=True)
    out = "figures/countries_summary_table.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  table → {out}")


def main():
    tasks    = []
    filtered = []   # (country, province, reason)

    for csv_path in sorted(glob.glob(f"{TS_ROOT}/*/*/data.csv")):
        if "zz " in csv_path or "(excluded)" in csv_path:
            continue
        parts   = csv_path.replace("\\", "/").split("/")
        region  = parts[-3]
        country = parts[-2]
        df      = pd.read_csv(csv_path, usecols=["province", "year", "month",
                                                  "total_cases", "tmean",
                                                  "total_prec"])
        for prov, grp in df.groupby("province"):
            seg = best_segment(grp)
            if seg is None:
                filtered.append((country, prov, skip_reason(grp)))
                continue
            if seg["tmean"].isna().all() or seg["total_prec"].isna().all():
                filtered.append((country, prov, "climate data entirely missing in best segment"))
                continue
            tasks.append((csv_path, region, country, prov))

    # Write filter log
    log_path = "filtered_provinces.txt"
    with open(log_path, "w") as f:
        f.write(f"Filtered provinces (MIN_TOTAL_CASES={MIN_TOTAL_CASES}, "
                f"MIN_MONTHS={MIN_MONTHS})\n")
        f.write(f"{'Country':<35} {'Province':<45} Reason\n")
        f.write("-" * 100 + "\n")
        for country, prov, reason in sorted(filtered):
            f.write(f"{country:<35} {prov:<45} {reason}\n")
    print(f"Filtered out {len(filtered)} provinces — see {log_path}")

    n_countries = len(set(t[2] for t in tasks))
    print(f"Running {len(tasks)} provinces across {n_countries} countries\n")

    n_workers = max(1, os.cpu_count() - 1)
    print(f"Running with {n_workers} parallel workers...\n")

    with mp.Pool(n_workers) as pool:
        all_results = pool.map(run_province_safe, tasks)

    results = [r for r in all_results if r is not None]
    print(f"\n{len(results)}/{len(tasks)} provinces succeeded")

    if results:
        print("\nGenerating tables...")
        make_country_tables(results)
        make_global_summary_table(results)
        make_trs_country_tables(results)

        n_total   = len(results)
        s_total   = sum(1 for r in results if any(r["S_finals"][s]   > r["threshold"]     for s in range(4)))
        trs_total = sum(1 for r in results if any(r["trs_scores"][s] > r["trs_threshold"] for s in range(4)))
        print(f"\nThreshold comparison ({n_total} provinces, any sign passing):")
        print(f"  S(k) final:   {s_total}/{n_total} ({s_total/n_total:.1%})")
        print(f"  TRS weighted: {trs_total}/{n_total} ({trs_total/n_total:.1%})")

        # Save results to CSV for downstream analysis
        import csv as _csv
        os.makedirs("figures", exist_ok=True)
        csv_out = "figures/province_results.csv"
        with open(csv_out, "w", newline="") as f:
            w = _csv.writer(f)
            w.writerow(["region","country","province",
                        "S_pp","S_pm","S_mp","S_mm",
                        "TRS_pp","TRS_pm","TRS_mp","TRS_mm",
                        "threshold","trs_threshold",
                        "best_sign","pct_above"])
            for r in results:
                w.writerow([r["region"], r["country"], r["province"]]
                           + r["S_finals"] + r["trs_scores"]
                           + [r["threshold"], r["trs_threshold"],
                              r["best_sign"], r["pct_above"]])
        print(f"  Results CSV → {csv_out}")

        # Refresh all_province_plots folder
        import shutil
        all_plots_dir = "figures/all_province_plots"
        os.makedirs(all_plots_dir, exist_ok=True)
        for r in results:
            safe_prov = r["province"].replace(" ", "_").replace("/", "-")
            src = os.path.join(TS_ROOT, r["region"], r["country"], "provinces",
                               f"{safe_prov}_bottomup.png")
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(all_plots_dir,
                                               f"{r['country']}_{safe_prov}_bottomup.png"))
        print(f"  Province plots → {all_plots_dir}/")


    print("Done.")


if __name__ == "__main__":
    main()
