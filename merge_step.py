import numpy as np
import itertools
import os


def _is_indirect(ori_node, prev_node, current_node, target_node, prev_type, network):
    """
    Recursively finds all sign-products of paths from current_node to target_node,
    avoiding revisiting ori_node or prev_node.
    Returns a list of accumulated sign products (each +1 or -1).
    """
    if current_node == target_node:
        return [prev_type]
    results = []
    for i in range(network.shape[0]):
        if network[current_node, i] != 0 and i != prev_node and i != ori_node:
            results.extend(
                _is_indirect(ori_node, current_node, i, target_node,
                             prev_type * int(network[current_node, i]), network)
            )
    return results


# ==============================
# Callable API
# ==============================
def run(surr_dir, num_component, max_D):
    """
    Merge 1D and higher-D surrogate results into a single adjacency matrix.

    Removes higher-D edges where the cause is already explained by an indirect
    path through the 1D network and the direct evidence isn't strong enough.

    Parameters
    ----------
    surr_dir      : folder containing Surrogate_dim*.npz files
    num_component : number of variables
    max_D         : highest dimension to merge up to

    Returns
    -------
    final_adjacency : (num_component x num_component) array, entries +1 / -1 / 0
    var_names       : variable name array
    """
    path_1d = os.path.join(surr_dir, "Surrogate_dim1.npz")
    data_1d = np.load(path_1d, allow_pickle=True)

    final_candidates_1d = data_1d["final_candidates"]
    final_types_1d      = data_1d["final_types"]
    var_names           = data_1d["var_names"]
    p_surrogate         = float(data_1d["p_surrogate"])
    sign_combos_1d      = list(itertools.product([1, -1], repeat=1))

    regulation_dim1 = np.zeros((num_component, num_component), dtype=float)
    for idx in range(len(final_candidates_1d)):
        combo, target = final_candidates_1d[idx]
        cause = int(combo[0])
        sign  = sign_combos_1d[int(final_types_1d[idx])][0]
        regulation_dim1[cause, int(target)] = sign

    final_adjacency = regulation_dim1.copy()

    for D in range(2, max_D + 1):
        path_d = os.path.join(surr_dir, f"Surrogate_dim{D}.npz")
        if not os.path.exists(path_d):
            continue
        data_d           = np.load(path_d, allow_pickle=True)
        final_candidates = data_d["final_candidates"]
        final_types      = data_d["final_types"]
        final_surrogate  = data_d["final_surrogate"]
        if len(final_candidates) == 0:
            continue

        sign_combos     = list(itertools.product([1, -1], repeat=D))
        regulation_temp = regulation_dim1.copy()
        for i, cand in enumerate(final_candidates):
            combo, target = cand
            signs = sign_combos[int(final_types[i])]
            for k, cause in enumerate(combo):
                regulation_temp[int(cause), int(target)] = signs[k]

        keep = np.ones((len(final_candidates), D), dtype=bool)
        for i, cand in enumerate(final_candidates):
            combo, target = cand
            target_int    = int(target)
            signs         = sign_combos[int(final_types[i])]
            for k in range(D):
                cause_k = int(combo[k])
                sk      = signs[k]
                indirect_products = []
                for j in range(num_component):
                    if regulation_temp[cause_k, j] != 0 and j != target_int:
                        indirect_products.extend(
                            _is_indirect(cause_k, cause_k, j, target_int,
                                         int(regulation_temp[cause_k, j]), regulation_temp)
                        )
                if sk in indirect_products:
                    direct_p = float(final_surrogate[i][k]) if len(final_surrogate[i]) > k else 1.0
                    if direct_p > p_surrogate:
                        keep[i, k] = False

        for i, cand in enumerate(final_candidates):
            combo, target = cand
            signs = sign_combos[int(final_types[i])]
            for k in range(D):
                if keep[i, k]:
                    final_adjacency[int(combo[k]), int(target)] = signs[k]

    print(f"  Final edges in adjacency matrix: {int(np.sum(final_adjacency != 0))}")
    return final_adjacency, var_names


# ==============================
# Interactive entry point
# ==============================
def main():
    print("Merge Step")
    surr_dir      = input("Enter path to surrogate_outputs folder: ")
    num_component = int(input("Enter number of variables: "))
    max_D         = int(input("Enter max dimension used: "))
    adj, names = run(surr_dir, num_component, max_D)
    print("\nVariable names:", names.tolist())
    print("Adjacency matrix:\n", adj)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()
