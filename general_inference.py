import numpy as np
import itertools
import matplotlib.pyplot as plt
import os
from joblib import Parallel, delayed


# ==============================
# Utilities
# ==============================
def compute_derivative(Y, dt):
    return np.gradient(Y, dt)


def compute_pairwise_diff(X):
    return X[:, None] - X[None, :]


def generate_sign_combinations(d):
    return list(itertools.product([1, -1], repeat=d))


def sign_label(sign_tuple):
    return "(" + ",".join(["+" if s == 1 else "-" for s in sign_tuple]) + ")"


def compute_S_R(score, thres_noise):
    loca_plus = score > thres_noise
    loca_minus = score < -thres_noise

    if not np.any(loca_plus) and not np.any(loca_minus):
        s = 1
    else:
        s = (np.sum(score[loca_plus]) + np.sum(score[loca_minus])) / \
            (abs(np.sum(score[loca_plus])) + abs(np.sum(score[loca_minus])))

    r = (np.sum(loca_plus) + np.sum(loca_minus)) / (score.size / 2)

    return s, r


# ==============================
# Core generalized RDS
# ==============================
def compute_RDS_general(X_list, Y, dt, type_self):
    """
    Correct GOBI-style generalized RDS
    """
    T = len(Y)
    D = len(X_list)

    f = np.gradient(Y, dt)

    # pairwise differences (vectorized once)
    X_diffs = [X[:, None] - X[None, :] for X in X_list]
    Y_d = Y[:, None] - Y[None, :]
    f_d = f[:, None] - f[None, :]

    num_type = 2 ** D
    score_list = np.zeros((T, T, num_type))

    sign_combos = list(itertools.product([1, -1], repeat=D))

    for idx, signs in enumerate(sign_combos):

        # -------------------------
        # Region mask (GOBI rule)
        # σ(i) * X_i^d > 0
        # -------------------------
        mask = np.ones((T, T), dtype=bool)
        for dX, s in zip(X_diffs, signs):
            if s == 1:
                mask &= (dX >= 0)
            else:
                mask &= (dX < 0)

        # -------------------------
        # Base score
        # -------------------------
        prod_X = np.ones((T, T))
        for dX in X_diffs:
            prod_X *= dX

        if type_self == 0 or np.isnan(type_self):
            score_tmp = prod_X * f_d

            # IMPORTANT: sign depends on σ
            sign_factor = np.prod(signs)

        elif type_self == -1:
            score_tmp = prod_X * Y_d * f_d

            # Only keep region where Y_d < 0
            mask &= (Y_d < 0)

            # GOBI rule: sign flip depends on σ
            sign_factor = -np.prod(signs)

        elif type_self == 1:
            score_tmp = prod_X * Y_d * f_d

            # Only keep region where Y_d >= 0
            mask &= (Y_d >= 0)

            sign_factor = np.prod(signs)

        else:
            raise ValueError("Invalid type_self")

        # -------------------------
        # Apply mask + sign
        # -------------------------
        score = np.zeros((T, T))
        score[mask] = sign_factor * score_tmp[mask]

        score_list[:, :, idx] = score

    return score_list


# ==============================
# Bottom-up RDS
# ==============================
def compute_RDS_bottomup(X_list, Y, dt, type_self, k_min=10):  # change: replaces compute_RDS_fast (windowed T×T); now accumulates pairs one time point at a time
    """
    Adds one time point at a time, computing only new pairs (k,j) and (j,k)
    for all j < k. Maintains running accumulators so each pair computed once.
    Returns S and R curves of length (T: k_min) indexed from k=k_min to k=T-1.
    """
    T = len(Y)
    D = len(X_list)
    f = compute_derivative(Y, dt)
    num_type = 2 ** D
    sign_combos = list(itertools.product([1, -1], repeat=D))

    num_steps = T - k_min
    S_curve = np.ones((num_type, num_steps))
    R_curve = np.zeros((num_type, num_steps))

    sum_pos    = np.zeros(num_type)
    sum_neg    = np.zeros(num_type)
    count      = np.zeros(num_type)
    total_pairs = 0

    for k in range(1, T):
        js = np.arange(k)

        # new pairs: (k vs all prior j) in both directions
        Y_d_new = np.concatenate([Y[k] - Y[js], Y[js] - Y[k]])
        f_d_new = np.concatenate([f[k] - f[js], f[js] - f[k]])
        X_diffs_new = [np.concatenate([X[k] - X[js], X[js] - X[k]]) for X in X_list]

        if type_self == -1:
            valid = Y_d_new < 0
        elif type_self == 1:
            valid = Y_d_new >= 0
        else:
            valid = np.ones(len(Y_d_new), dtype=bool)

        Y_d_v     = Y_d_new[valid]
        f_d_v     = f_d_new[valid]
        X_diffs_v = [xd[valid] for xd in X_diffs_new]

        prod_X_v = np.ones(len(Y_d_v))
        for xd in X_diffs_v:
            prod_X_v *= xd

        if type_self == 0 or np.isnan(type_self):
            score_base = prod_X_v * f_d_v
        else:
            score_base = prod_X_v * Y_d_v * f_d_v

        total_pairs += 2 * k

        for idx, signs in enumerate(sign_combos):
            sign_mask = np.ones(len(Y_d_v), dtype=bool)
            for xd_v, s in zip(X_diffs_v, signs):
                if s == 1:
                    sign_mask &= (xd_v >= 0)
                else:
                    sign_mask &= (xd_v < 0)

            sign_factor = -np.prod(signs) if type_self == -1 else np.prod(signs)
            scores = sign_factor * score_base[sign_mask]

            lp = scores > 0
            lm = scores < 0
            sum_pos[idx] += scores[lp].sum()
            sum_neg[idx] += scores[lm].sum()
            count[idx]   += lp.sum() + lm.sum()

        if k >= k_min:
            step = k - k_min
            for idx in range(num_type):
                den = abs(sum_pos[idx]) + abs(sum_neg[idx])
                S_curve[idx, step] = 1.0 if den == 0 else (sum_pos[idx] + sum_neg[idx]) / den
                R_curve[idx, step] = count[idx] / total_pairs if total_pairs > 0 else 0.0

    return S_curve, R_curve


# ==============================
# TRS computation
# ==============================
def compute_TRS(S_total_list, R_total_list, thres_S, thres_R):
    num_pair, num_type, num_data = S_total_list.shape
    TRS = np.zeros((num_pair, num_type))

    for i in range(num_pair):
        for j in range(num_type):
            S_tmp = S_total_list[i, j, :]
            R_tmp = R_total_list[i, j, :]

            S_proc = (S_tmp > thres_S).astype(float)
            R_proc = (R_tmp > thres_R).astype(float)

            if np.sum(R_proc) == 0:
                TRS[i, j] = np.nan
            else:
                TRS[i, j] = np.sum(S_proc * R_proc) / np.sum(R_proc)

    return TRS


# ==============================
# Heatmap plotting
# ==============================
def plot_heatmap(TRS, pair_labels, type_labels, title):
    fig, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(TRS, cmap='Blues', vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(type_labels)))
    ax.set_yticks(np.arange(len(pair_labels)))

    ax.set_xticklabels(type_labels)
    ax.set_yticklabels(pair_labels)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")

    # annotate values
    for i in range(TRS.shape[0]):
        for j in range(TRS.shape[1]):
            val = TRS[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black")

    ax.set_title(title)
    fig.colorbar(im)

    plt.tight_layout()
    plt.show()


# ==============================
# Regulation curves plot
# ==============================
def plot_regulation_curves(rds_path, pair_idx=0, out_dir=None):
    data         = np.load(rds_path, allow_pickle=True)
    S_total_list = data["S_total_list"]
    t_fit        = data["t_fit"]
    k_min        = int(data["k_min"])
    pairs        = data["pairs"]
    var_names    = data["var_names"].tolist()

    combo, target = pairs[pair_idx]
    D        = len(combo)
    num_type = 2 ** D
    sign_combos = list(itertools.product([1, -1], repeat=D))

    # x-axis: the time points from k_min to end of t_fit
    t_axis = t_fit[k_min:]

    fig, ax = plt.subplots(figsize=(12, 4))
    for idx, signs in enumerate(sign_combos):
        label = "(" + ",".join(["+" if s == 1 else "-" for s in signs]) + ")"
        ax.plot(t_axis, S_total_list[pair_idx, idx, :], label=label)

    pair_str = "(" + ",".join([var_names[c] for c in combo]) + f") → {var_names[target]}"
    ax.set_title(f"Regulation curves: {pair_str}")
    ax.set_xlabel("Time")
    ax.set_ylabel("S (cumulative regulation score)")
    ax.legend()
    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    plt.tight_layout()

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f"reg_curves_pair{pair_idx}.png")
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved → {save_path}")
    else:
        plt.show()

    plt.close(fig)


# ==============================
# Pair worker (module-level so joblib can pickle it)
# ==============================
def _process_pair(y_norm, combo, target, dt, type_self, k_min):  # change: replaces _process_segment; each worker now handles one pair over the full series
    X_list = [y_norm[:, c] for c in combo]
    Y = y_norm[:, target]
    return compute_RDS_bottomup(X_list, Y, dt, type_self, k_min)


# ==============================
# Run bottom-up over all pairs
# ==============================

def run_bottomup(y_norm, pairs, dt, type_self, k_min=10):  
    # change: parallelizes over pairs instead of windows
    results = Parallel(n_jobs=-1, prefer="threads")(
        delayed(_process_pair)(y_norm, combo, target, dt, type_self, k_min)
        for combo, target in pairs
    )

    num_steps = results[0][0].shape[1]
    num_type  = results[0][0].shape[0]
    S = np.zeros((len(pairs), num_type, num_steps))
    R = np.zeros((len(pairs), num_type, num_steps))
    for j, (S_curve, R_curve) in enumerate(results):
        S[j] = S_curve
        R[j] = R_curve

    return S, R


# ==============================
# Callable inference step
# ==============================
def run_inference(options_path, D, out_dir="inference_outputs",
                  target_only_idx=None, plot=True, k_min=10):
    data = np.load(options_path, allow_pickle=True)
    y_norm        = data["y_norm"]   # change: reads y_norm + t_fit instead of y_total
    t_fit         = data["t_fit"]
    num_component = int(data["num_component"])
    type_self     = data["type_self"]
    var_names     = data["var_names"].tolist()
    thres_S       = float(data["thres_S"])
    thres_R       = float(data["thres_R"])
    thres_TRS     = float(data["thres_TRS"])
    dt            = float(t_fit[1] - t_fit[0])   # change: dt derived from t_fit, not a fixed param

    variables   = list(range(num_component))
    sign_combos = generate_sign_combinations(D)

    pairs, pair_labels = [], []
    for target in variables:
        if target_only_idx is not None:
            predictors = (
                [v for v in variables if v != target and v != target_only_idx]
                if target != target_only_idx
                else [v for v in variables if v != target]
            )
        else:
            predictors = [v for v in variables if v != target]
        for combo in itertools.combinations(predictors, D):
            pairs.append((combo, target))
            pair_labels.append(
                "(" + ",".join([var_names[c] for c in combo]) + f")→{var_names[target]}"
            )

    num_pair  = len(pairs)
    num_type  = 2 ** D
    num_steps = len(t_fit) - k_min

    S_total_list, R_total_list = run_bottomup(y_norm, pairs, dt, type_self, k_min)
    TRS = compute_TRS(S_total_list, R_total_list, thres_S, thres_R)

    if plot:
        type_labels = [sign_label(s) for s in sign_combos]
        plot_heatmap(TRS, pair_labels, type_labels, f"{D}D TRS Heatmap")

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"RDS_dim{D}.npz")
    np.savez(  # change: saves t_fit + k_min; S_total_list third dim is now time steps not window index
        save_path,
        S_total_list=S_total_list, R_total_list=R_total_list,
        t_fit=t_fit, k_min=k_min,
        pairs=np.array(pairs, dtype=object),
        var_names=np.array(var_names),
        num_component=num_component, num_pair=num_pair,
        num_type=num_type, num_steps=num_steps,
        thres_S=thres_S, thres_R=thres_R, thres_TRS=thres_TRS,
    )
    print(f"Saved RDS data for D={D} → {save_path}")
    return save_path


# ==============================
# Main
# ==============================
def main():
    print("=== General Inference (Sequential until max D) ===")

    file_path = input("Enter path to processed .npz file: ")
    _d        = np.load(file_path, allow_pickle=True)
    var_names = _d["var_names"].tolist()
    max_D     = int(_d["max_D"])

    print(f"\nMaximum inference dimension: {max_D}")
    print("\nVariables:", var_names)

    target_only_name = input("Enter variable name to be target-only (or press Enter for none): ")
    target_only_idx  = None if target_only_name.strip() == "" else var_names.index(target_only_name)

    k_min = int(input("Enter k_min (minimum time points before recording, default 10): ") or 10)

    for D in range(1, max_D + 1):
        proceed = input(f"\nProceed with {D}D inference? (press Enter to continue, type n to skip): ")
        if proceed.lower() == "n":
            continue
        print(f"\nRunning {D}D inference...")
        run_inference(file_path, D, target_only_idx=target_only_idx, plot=True, k_min=k_min)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()
