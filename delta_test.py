import numpy as np
import os
import itertools
from scipy.stats import wilcoxon


# ==============================
# Helper: generate sign combos
# ==============================
def generate_sign_combinations(D):
    return list(itertools.product([1, -1], repeat=D))


# ==============================
# Helper: get neighbors (1 flip)
# ==============================
def get_neighbors(sign):
    neighbors = []
    for i in range(len(sign)):
        flipped = list(sign)
        flipped[i] *= -1
        neighbors.append(tuple(flipped))
    return neighbors


# ==============================
# Threshold functions
# ==============================
def S_threshold(S, thres):
    return (S > thres).astype(float)


def R_threshold(R, thres):
    return (R > thres).astype(float)


# ==============================
# Callable API
# ==============================
def run(rds_path, alpha_delta=0.05, out_dir="delta_outputs"):
    data = np.load(rds_path, allow_pickle=True)
    S_total_list = data["S_total_list"]
    R_total_list = data["R_total_list"]
    pairs        = data["pairs"]
    var_names    = data["var_names"]
    thres_S      = float(data["thres_S"])
    thres_R      = float(data["thres_R"])
    thres_TRS    = float(data["thres_TRS"])
    num_pair     = int(data["num_pair"])
    num_type     = int(data["num_type"])
    D            = int(np.log2(num_type))

    print(f"\nDetected dimension: {D}")

    sign_combos   = generate_sign_combinations(D)
    sign_to_index = {s: i for i, s in enumerate(sign_combos)}

    TRS_total = np.zeros((num_pair, num_type))
    for i in range(num_pair):
        for j in range(num_type):
            S_proc = S_threshold(S_total_list[i, j, :], thres_S)
            R_proc = R_threshold(R_total_list[i, j, :], thres_R)
            denom  = np.sum(R_proc)
            TRS_total[i, j] = np.sum(S_proc * R_proc) / denom if denom > 0 else 0.0

    delta_candidate_list, delta_type_list = [], []
    for i in range(num_pair):
        for k in range(num_type):
            if TRS_total[i, k] > thres_TRS:
                delta_candidate_list.append(pairs[i])
                delta_type_list.append(k)

    delta_candidate_list = np.array(delta_candidate_list, dtype=object)
    delta_type_list      = np.array(delta_type_list)
    num_candidate_delta  = len(delta_candidate_list)
    print(f"Number of candidates: {num_candidate_delta}")

    delta_list = np.zeros((num_candidate_delta, D))

    for idx in range(num_candidate_delta):
        pair      = delta_candidate_list[idx]
        type_idx  = delta_type_list[idx]
        sign      = sign_combos[type_idx]
        neighbors = get_neighbors(sign)

        pair_idx = next(
            (i for i in range(num_pair) if tuple(pairs[i]) == tuple(pair)), None
        )
        if pair_idx is None:
            continue

        S_ori_proc = S_total_list[pair_idx, type_idx, :] * R_threshold(
            R_total_list[pair_idx, type_idx, :], thres_R
        )
        S_ori_proc[S_ori_proc == 0] = np.nan

        for n_idx, neigh_sign in enumerate(neighbors):
            if neigh_sign not in sign_to_index:
                continue
            neigh_idx = sign_to_index[neigh_sign]
            if not (TRS_total[pair_idx, neigh_idx] > thres_TRS):
                delta_list[idx, n_idx] = np.nan
                continue

            S_neigh_proc = S_total_list[pair_idx, neigh_idx, :] * R_threshold(
                R_total_list[pair_idx, neigh_idx, :], thres_R
            )
            S_neigh_proc[S_neigh_proc == 0] = np.nan

            delta = (S_ori_proc - S_neigh_proc)
            delta = delta[~np.isnan(delta)]

            if len(delta) == 0:
                p = np.nan
            elif len(delta) >= 25:
                try:
                    _, p = wilcoxon(delta, alternative='greater')
                except Exception:
                    p = np.nan
            else:
                p = float(np.sum(delta < -1e-2) / len(delta))

            delta_list[idx, n_idx] = p

    print(f"\n=== FINAL SURVIVING REGULATIONS (alpha={alpha_delta}) ===\n")
    for idx in range(num_candidate_delta):
        valid_p  = delta_list[idx][~np.isnan(delta_list[idx])]
        survived = len(valid_p) == 0 or np.all(valid_p < alpha_delta)
        if survived:
            combo, target = delta_candidate_list[idx]
            sign_str = "(" + ",".join(["+" if s == 1 else "-" for s in sign_combos[delta_type_list[idx]]]) + ")"
            print(f"{sign_str}  {[var_names[c] for c in combo]} → {var_names[target]}")

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"Delta_dim{D}.npz")
    np.savez(
        save_path,
        delta_list=delta_list,
        delta_candidate_list=delta_candidate_list,
        delta_type_list=delta_type_list,
        TRS_total=TRS_total,
        num_candidate_delta=num_candidate_delta,
        pairs=pairs,
        var_names=var_names,
        alpha_delta=alpha_delta,
    )
    print(f"\nSaved delta results → {save_path}")
    return save_path


# ==============================
# Interactive entry point
# ==============================
def main():
    print("=== ND Delta Test ===")
    file_path   = input("Enter path to RDS_dim*.npz file: ")
    alpha_delta = float(input("Enter significance level (default 0.05): ") or 0.05)
    run(file_path, alpha_delta=alpha_delta)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()