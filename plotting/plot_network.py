import numpy as np
import os
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


# ==============================
# Callable API
# ==============================
def run(surr_dir="surrogate_outputs", out_dir="figures"):
    files = [f for f in os.listdir(surr_dir) if f.startswith("Surrogate_dim")]
    if not files:
        print("No surrogate files found.")
        return None

    G = nx.DiGraph()
    for f in files:
        path = os.path.join(surr_dir, f)
        data = np.load(path, allow_pickle=True)
        candidates = data["final_candidates"]
        types      = data["final_types"]
        var_names  = data["var_names"]
        D = int(f.split("dim")[1].split(".")[0])
        sign_combos = list(itertools.product([1, -1], repeat=D))
        for i in range(len(candidates)):
            combo, target = candidates[i]
            sign = sign_combos[types[i]]
            for idx, cause in enumerate(list(combo)):
                reg_type = "positive" if sign[idx] == 1 else "negative"
                G.add_edge(var_names[cause], var_names[target], regulation=reg_type)

    pos = nx.spring_layout(G, k=0.5, seed=42)
    plt.figure(figsize=(5, 5))
    nx.draw_networkx_nodes(G, pos, node_size=1600, node_color='lightblue', edgecolors='black')
    nx.draw_networkx_labels(G, pos, font_size=10, font_weight='bold')

    pos_edges = [(u, v) for u, v, d in G.edges(data=True) if d['regulation'] == 'positive']
    neg_edges = [(u, v) for u, v, d in G.edges(data=True) if d['regulation'] == 'negative']

    nx.draw_networkx_edges(G, pos, edgelist=pos_edges, edge_color='red',
                           arrows=True, arrowsize=30, width=2,
                           connectionstyle='arc3,rad=0.1',
                           min_source_margin=15, min_target_margin=15)
    nx.draw_networkx_edges(G, pos, edgelist=neg_edges, edge_color='blue',
                           arrows=True, arrowsize=30, width=2, style='dashed',
                           connectionstyle='arc3,rad=0.1',
                           min_source_margin=15, min_target_margin=15)

    plt.legend(
        handles=[Line2D([0], [0], color='red', linewidth=2),
                 Line2D([0], [0], color='blue', linewidth=2, linestyle='--')],
        labels=['Positive', 'Negative'], loc='best', frameon=False,
    )
    plt.title("Final Causal Network")

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, "final_network.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved to {save_path}")
    plt.tight_layout()
    plt.show()
    return save_path


# ==============================
# Interactive entry point
# ==============================
def main():
    print("=== Plot Final Network ===")
    run()


if __name__ == "__main__":
    main()