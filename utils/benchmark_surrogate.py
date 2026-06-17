"""
benchmark_surrogate.py

Benchmarks the surrogate shuffle loop. The vectorized version (Fix)
precomputes dengue quantities once and scores all 100 shuffles in a single
array op instead of calling compute_RDS_general 100 times per cause.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from general_inference import compute_RDS_general


# returns a single score for how consistently dengue moves in the expected direction
def score(score_matrix):
    loca_plus  = score_matrix > 0
    loca_minus = score_matrix < 0
    if not np.any(loca_plus) and not np.any(loca_minus):
        return 1.0
    num = np.sum(score_matrix[loca_plus]) + np.sum(score_matrix[loca_minus])
    den = np.abs(np.sum(score_matrix[loca_plus])) + np.abs(np.sum(score_matrix[loca_minus]))
    return num / den if den != 0 else 0


# same as score() but for a (100, T, T) block; scores all 100 shuffles at once
def score_batch(evidence_block):
    has_signal = (evidence_block > 0).any(axis=(1, 2)) | (evidence_block < 0).any(axis=(1, 2))
    pos = evidence_block.clip(min=0).sum(axis=(1, 2))
    neg = evidence_block.clip(max=0).sum(axis=(1, 2))
    return np.where(has_signal, (pos + neg) / (np.abs(pos) + np.abs(neg) + 1e-12), 1.0)


# original: same as inner loop in surrogate_test.py but with the z-test and p-value left out
# shuffles one cause at a time, calls compute_RDS_general each time
def surrogate_original(causes, dengue, regulation_type, num_shuffles=100):
    for cause_idx, cause_values in enumerate(causes):
        boot_scores = []
        for _ in range(num_shuffles):
            causes_shuffled = causes.copy()
            causes_shuffled[cause_idx] = np.random.permutation(cause_values)
            rds_output = compute_RDS_general(causes_shuffled, dengue, 1 / len(dengue), 0)
            boot_scores.append(score(rds_output[:, :, regulation_type]))


# vectorized version: stack all shuffles into one array and score simultaneously;
# dengue quantities precomputed once outside the loop
def surrogate_fix(causes, dengue, regulation_type, num_shuffles=100):
    assert regulation_type == 0  # this function only tests Rain→Temp→Dengue, where both causes are positive (+,+)

    # dengue is never shuffled, so its rate and pairwise differences stay the same every iteration
    dengue_rate      = np.gradient(dengue, 1 / len(dengue))
    dengue_rate_diff = dengue_rate[:, None] - dengue_rate[None, :]
    fixed_cause_diffs = [c[:, None] - c[None, :] for c in causes]

    for cause_idx, cause_values in enumerate(causes):

        # vectorize: generate all 100 shuffles at once and stack into a single (100, T, T) array
        all_shuffles      = np.array([np.random.permutation(cause_values) for _ in range(num_shuffles)])
        shuffled_cause_diff = all_shuffles[:, :, None] - all_shuffles[:, None, :]

        # both rainfall and temperature must have increased for Rain→Temp→Dengue (+,+)
        rain_diff = shuffled_cause_diff          if cause_idx == 0 else fixed_cause_diffs[0][None]
        temp_diff = fixed_cause_diffs[1][None]   if cause_idx == 0 else shuffled_cause_diff

        both_causes_positive = (rain_diff >= 0) & (temp_diff >= 0)
        joint_cause_effect   = rain_diff * temp_diff

        # score all 100 shuffles at once instead of one at a time
        score_batch(np.where(both_causes_positive, joint_cause_effect * dengue_rate_diff[None], 0.0))


# synthetic monthly data with tropical seasonal patterns (rain/temp/dengue)
def make_windows(n, T=12, seed=42):
    rng    = np.random.default_rng(seed)
    months = np.linspace(0, 2 * np.pi, T, endpoint=False)
    windows = []
    for _ in range(n):
        rain   = np.clip(150 + 120 * np.sin(months - 0.8) + rng.normal(0, 20, T), 0, None)
        temp   = 27 + 3 * np.sin(months) + rng.normal(0, 0.5, T)
        dengue = np.clip(500 + 200 * np.sin(months + 1.0) + rng.normal(0, 50, T), 0, None)
        windows.append((rain, temp, dengue))
    return windows


def run_benchmark(T, num_windows, num_shuffles=100, num_trials=3, regulation=0):
    windows = make_windows(num_windows, T=T)
    print(f"T={T}: {num_windows} windows, {num_shuffles} shuffles, 2 causes")

    times = {}
    for label, fn in [("Original", surrogate_original), ("Fix", surrogate_fix)]:
        best = float("inf")
        for _ in range(num_trials):
            np.random.seed(0)
            t0 = time.perf_counter()
            for rain, temp, dengue in windows:
                fn([rain, temp], dengue, regulation, num_shuffles)
            best = min(best, time.perf_counter() - t0)
        times[label] = best
        print(f"  {label.strip()}: {best:.2f}s")

    speedup = times["Original"] / times["Fix"]
    print(f"  Speedup: {speedup:.1f}x\n")
    return times, speedup


if __name__ == "__main__":

    NUM_WINDOWS  = 348
    NUM_SHUFFLES = 100
    REGULATION   = 0

    all_results = {}
    for T in [12, 120]:
        times, speedup = run_benchmark(T, NUM_WINDOWS, NUM_SHUFFLES, num_trials=1)
        all_results[T] = (times, speedup)

    # plot both side by side
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle(f"Surrogate Speed: Original vs Fix ({NUM_WINDOWS} windows, {NUM_SHUFFLES} shuffles)",
                 fontsize=12, fontweight="bold")

    for ax, T in zip(axes, [12, 120]):
        times, speedup = all_results[T]
        labels = ["Original", "Fix"]
        values = [times["Original"], times["Fix"]]
        colors = ["#d9534f", "#5cb85c"]
        bars = ax.bar(labels, values, color=colors, width=0.4)
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, val + max(values) * 0.02,
                    f"{val:.2f}s", ha="center", va="bottom", fontsize=11)
        ax.set_ylabel("Time (seconds)")
        ax.set_title(f"T={T}  —  {speedup:.1f}x faster")
        ax.set_ylim(0, max(values) * 1.3)

    plt.tight_layout()
    plt.savefig("benchmark_surrogate.png", dpi=150)
    plt.show()
    print("Plot saved to benchmark_surrogate.png")
