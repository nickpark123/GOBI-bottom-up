import numpy as np
import os
from statsmodels.stats.weightstats import ztest
from scipy.stats import chi2
from joblib import Parallel, delayed
import itertools


# ==============================
# Compute RDS
# ==============================
def compute_score(score_matrix):
    loca_plus = score_matrix > 0
    loca_minus = score_matrix < 0

    if not np.any(loca_plus) and not np.any(loca_minus):
        return 1.0

    num = np.sum(score_matrix[loca_plus]) + np.sum(score_matrix[loca_minus])
    den = np.abs(np.sum(score_matrix[loca_plus])) + np.abs(np.sum(score_matrix[loca_minus]))

    return num / den if den != 0 else 0


# ==============================
# Module-level worker (must be at module level for joblib pickling)
# ==============================
def _process_candidate(i, boot_candidate_list, boot_type_list, y_total, num_boot):
    from general_inference import compute_RDS_general

    pair     = boot_candidate_list[i]
    type_idx = int(boot_type_list[i])
    combo, target = pair
    causes = list(combo)
    num_data = len(y_total)
    p_total_per_cause = [[] for _ in causes]

    for j in range(num_data):
        y_tmp = np.array(y_total[j], dtype=float)
        C     = [y_tmp[:, c] for c in causes]
        T     = y_tmp[:, int(target)]
        dt    = 1.0 / len(T)

        sl    = compute_RDS_general(C, T, dt, 0)
        s_ori = compute_score(sl[:, :, type_idx])

        for ci, c_series in enumerate(C):
            boot_scores = []
            for _ in range(num_boot):
                C_shuf     = C.copy()
                C_shuf[ci] = np.random.permutation(c_series)
                sl_shuf    = compute_RDS_general(C_shuf, T, dt, 0)
                boot_scores.append(compute_score(sl_shuf[:, :, type_idx]))

            bv = np.array(boot_scores)
            bv = bv[~np.isnan(bv)]
            if len(bv) < 5 or np.std(bv) == 0:
                p_total_per_cause[ci].append(np.nan)
            else:
                _, pv = ztest(bv, value=s_ori, alternative='smaller')
                p_total_per_cause[ci].append(pv)

    fisher_results = []
    for p_vals in p_total_per_cause:
        pv = np.array(p_vals)
        pv = pv[~np.isnan(pv)]
        if len(pv) == 0:
            fisher_results.append(0)
            continue
        pv   = np.clip(pv, 1e-12, 1.0)
        stat = -2 * np.sum(np.log(pv))
        fisher_results.append(float(1.0 - chi2.cdf(stat, 2 * len(pv))))
    return fisher_results


# ==============================
# Callable API
# ==============================
def run(rds_path, delta_path, options_path, num_boot=100, out_dir="surrogate_outputs"):
    rds      = np.load(rds_path,      allow_pickle=True)
    delta    = np.load(delta_path,    allow_pickle=True)
    data_npz = np.load(options_path,  allow_pickle=True)

    var_names            = rds["var_names"]
    y_total              = data_npz["y_total"]
    p_delta              = float(data_npz["p_delta"])
    p_surrogate          = float(data_npz["p_surrogate"])
    delta_list           = delta["delta_list"]
    delta_candidate_list = delta["delta_candidate_list"]
    delta_type_list      = delta["delta_type_list"]
    num_candidate_delta  = len(delta_candidate_list)
    D_fallback           = int(np.log2(int(rds["num_type"])))

    boot_candidate_list, boot_type_list = [], []
    for i in range(num_candidate_delta):
        pv = delta_list[i][~np.isnan(delta_list[i])]
        if len(pv) > 0 and np.all(pv <= p_delta):
            boot_candidate_list.append(delta_candidate_list[i])
            boot_type_list.append(delta_type_list[i])

    boot_candidate_list = np.array(boot_candidate_list, dtype=object)
    boot_type_list      = np.array(boot_type_list)
    num_candidate_boot  = len(boot_candidate_list)
    D = int(len(boot_candidate_list[0][0])) if num_candidate_boot > 0 else D_fallback

    print(f"\nCandidates after delta test: {num_candidate_boot}")

    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"Surrogate_dim{D}.npz")

    if num_candidate_boot == 0:
        print("No candidates after delta test.")
        np.savez(save_path,
                 final_candidates=np.array([], dtype=object),
                 final_types=np.array([]),
                 final_surrogate=np.array([]),
                 var_names=var_names,
                 p_surrogate=p_surrogate)
        print(f"Saved empty surrogate results → {save_path}")
        return save_path

    surrogate_list = Parallel(n_jobs=-1)(
        delayed(_process_candidate)(i, boot_candidate_list, boot_type_list, y_total, num_boot)
        for i in range(num_candidate_boot)
    )
    surrogate_list = np.array(surrogate_list)

    final_candidates, final_types, final_surrogate = [], [], []
    for i in range(num_candidate_boot):
        pv = np.array(surrogate_list[i])
        pv = pv[~np.isnan(pv)]
        if len(pv) > 0 and np.all(pv < p_surrogate):
            final_candidates.append(boot_candidate_list[i])
            final_types.append(boot_type_list[i])
            final_surrogate.append(surrogate_list[i])

    print(f"\nFinal surviving regulations: {len(final_candidates)}")

    sign_combos_d = list(itertools.product([1, -1], repeat=D))
    print("\n=== FINAL SURVIVING REGULATIONS (AFTER SURROGATE TEST) ===\n")
    for i, pair in enumerate(final_candidates):
        combo, target = pair
        sign_str = "(" + ",".join(["+" if s == 1 else "-" for s in sign_combos_d[final_types[i]]]) + ")"
        print(f"{sign_str}  {[var_names[c] for c in combo]} → {var_names[int(target)]}")

    np.savez(
        save_path,
        final_candidates=np.array(final_candidates, dtype=object),
        final_types=np.array(final_types),
        final_surrogate=np.array(final_surrogate),
        var_names=var_names,
        p_surrogate=p_surrogate,
    )
    print(f"\nSaved surrogate results → {save_path}")
    return save_path


# ==============================
# Interactive entry point
# ==============================
def main():
    print("=== ND Surrogate Test ===")
    rds_path   = input("Enter path to RDS_dim*.npz: ")
    delta_path = input("Enter path to Delta_dim*.npz: ")
    data_path  = input("Enter path to data_with_options.npz file: ")
    num_boot   = int(input("Enter number of bootstrap samples (default 100): ") or 100)
    run(rds_path, delta_path, data_path, num_boot=num_boot)


# ==============================
# Run
# ==============================
if __name__ == "__main__":
    main()