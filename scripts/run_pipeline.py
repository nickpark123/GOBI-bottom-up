"""
run_pipeline.py

End-to-end GOBI causal inference pipeline for any region CSV.

Usage (single region):
    run_pipeline("Time_series/timeseries_region_1.csv", type_self=-1, max_D=2)

Usage (all regions in a folder):
    run_all_regions("Time_series/", type_self=-1, max_D=2)

Output folders (all per-region subfolders derived from CSV filename):
    interpolation_results/
    processed_data/
    inference_outputs/<region>/
    delta_outputs/<region>/
    surrogate_outputs/<region>/
    figures/<region>/
"""

import numpy as np
import os
import glob
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.lines import Line2D

from interpolation_module import run as run_interpolation
from options import run as run_options
from general_inference import run_inference
from delta_test import run as run_delta
from surrogate_test import run as run_surrogate
from merge_step import run as run_merge


# ==============================
# Plot helper
# ==============================

def _plot_adjacency(final_adjacency, var_names, out_dir):
    G = nx.DiGraph()
    n = final_adjacency.shape[0]
    for i in range(n):
        for j in range(n):
            if final_adjacency[i, j] != 0:
                reg = "positive" if final_adjacency[i, j] > 0 else "negative"
                G.add_edge(var_names[i], var_names[j], regulation=reg)

    pos = nx.spring_layout(G, k=0.5, seed=42)
    fig, ax = plt.subplots(figsize=(5, 5))
    nx.draw_networkx_nodes(G, pos, node_size=1600, node_color="lightblue",
                           edgecolors="black", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight="bold", ax=ax)

    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d["regulation"] == "positive"]
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d["regulation"] == "negative"]

    nx.draw_networkx_edges(G, pos, edgelist=pos_edges, edge_color="red",
                           arrows=True, arrowsize=30, width=2,
                           connectionstyle="arc3,rad=0.1",
                           min_source_margin=15, min_target_margin=15, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=neg_edges, edge_color="blue",
                           arrows=True, arrowsize=30, width=2, style="dashed",
                           connectionstyle="arc3,rad=0.1",
                           min_source_margin=15, min_target_margin=15, ax=ax)
    ax.legend(
        handles=[Line2D([0], [0], color="red",  linewidth=2),
                 Line2D([0], [0], color="blue", linewidth=2, linestyle="--")],
        labels=["Positive", "Negative"], loc="best", frameon=False,
    )
    ax.set_title("Final Causal Network")

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "final_network.png")
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


# ==============================
# Pipeline entry point
# ==============================

def run_pipeline(
    csv_path,
    type_self=0,
    max_D=2,
    time_interval=0.1,
    k_min=10,                # change: added k_min, removed overlapping_ratio and window_size_ori
    p_delta=0.01,
    p_surrogate=0.001,
    alpha_delta=0.05,
    num_boot=100,
):
    """Run the full GOBI causal inference pipeline for one region."""
    region_name = os.path.basename(csv_path).replace(".csv", "")
    print(f"\n{'=' * 60}")
    print(f"GOBI Pipeline: {region_name}")
    print(f"{'=' * 60}")

    interp_dir = "interpolation_results"
    opts_dir   = "processed_data"
    infer_dir  = os.path.join("inference_outputs", region_name)
    delta_dir  = os.path.join("delta_outputs",     region_name)
    surr_dir   = os.path.join("surrogate_outputs", region_name)
    fig_dir    = os.path.join("figures",           region_name)

    print("\n[1/7] Interpolation")
    interp_path = run_interpolation(  # change: no longer passes overlapping_ratio or window_size_ori
        csv_path, time_interval, out_dir=interp_dir
    )

    print("[2/7] Options")
    opts_path = run_options(
        interp_path, type_self, max_D=max_D,
        p_delta=p_delta, p_surrogate=p_surrogate, out_dir=opts_dir
    )

    opts_data      = np.load(opts_path, allow_pickle=True)
    resolved_max_D = int(opts_data["max_D"])
    num_component  = int(opts_data["num_component"])

    for D in range(1, resolved_max_D + 1):
        print(f"\n[D={D}] Inference")
        rds_path = run_inference(opts_path, D, out_dir=infer_dir, plot=False, k_min=k_min)

        print(f"[D={D}] Delta test")
        delta_path = run_delta(rds_path, alpha_delta=alpha_delta, out_dir=delta_dir)

        print(f"[D={D}] Surrogate  (num_boot={num_boot})")
        run_surrogate(rds_path, delta_path, opts_path, num_boot=num_boot, out_dir=surr_dir)

    print("\n[6/7] Merge")
    final_adjacency, var_names = run_merge(surr_dir, num_component, resolved_max_D)

    print("[7/7] Plot")
    fig_path = _plot_adjacency(final_adjacency, var_names.tolist(), fig_dir)

    print(f"\nDone → {fig_path}\n")
    return final_adjacency


# ==============================
# Batch runner
# ==============================

def run_all_regions(folder_path, **kwargs):
    """
    Run the pipeline on every CSV in folder_path.

    Example:
        run_all_regions("Time_series/", type_self=-1, max_D=2)
    """
    csv_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))
    if not csv_files:
        print(f"No CSV files found in {folder_path}")
        return {}

    print(f"Found {len(csv_files)} region(s) to process.")
    results = {}
    for csv_path in csv_files:
        region = os.path.basename(csv_path).replace(".csv", "")
        try:
            results[region] = run_pipeline(csv_path, **kwargs)
        except Exception as e:
            print(f"\nERROR [{region}]: {e}")
            results[region] = None

    n_ok  = sum(v is not None for v in results.values())
    n_err = len(results) - n_ok
    print(f"\nAll done: {n_ok} succeeded, {n_err} failed.")
    return results


# ==============================
# Run
# ==============================

if __name__ == "__main__":
    run_pipeline(
        "Time_series/timeseries_region_1.csv",
        type_self=0,
        max_D=2,
    )
