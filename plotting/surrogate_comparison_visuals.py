"""
Slide-ready visuals for the synthetic surrogate comparison.

The comparison asks two different questions:
  1. Power: when dD*/dt is truly regulated by -R + T, do we detect it?
  2. Specificity: when D* only shares seasonal structure with R/T, do we avoid
     calling that a regulatory link?

Outputs are written to figures/synthetic_slide_visuals/.
"""
import os
import argparse

_CACHE_DIR = os.path.join("/tmp", "gobi_synthetic_plot_cache")
os.makedirs(_CACHE_DIR, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", _CACHE_DIR)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_CACHE_DIR, "matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from matplotlib.patches import FancyArrowPatch

from synthetic_test import aaft, make_data, null_pvalue, shuffle


OUT_DIR = "figures/synthetic_slide_visuals"
ALPHA = 0.05
N_TRIALS = 100
N_SURR = 100
SIGN_IDX = 2  # (-,+), the hypothesized regulation type
METHODS = ["AAFT", "Random permutation"]
REPORTED_COUNTS = {
    "real": {"AAFT": 100, "Random permutation": 100},
    "spurious": {"AAFT": 8, "Random permutation": 41},
}


def _ensure_outdir():
    os.makedirs(OUT_DIR, exist_ok=True)


def _trial(scenario, seed):
    R, T, D = make_data(scenario, seed=seed)

    # Seed each null separately so the figure is reproducible even if one method
    # changes its implementation later.
    np.random.seed(seed + 100_000)
    _, _, p_aaft = null_pvalue(R, T, D, aaft, SIGN_IDX, n_surr=N_SURR)

    np.random.seed(seed + 200_000)
    _, _, p_shuffle = null_pvalue(R, T, D, shuffle, SIGN_IDX, n_surr=N_SURR)
    return p_aaft, p_shuffle


def run_trials():
    seeds = np.arange(10_000, 10_000 + N_TRIALS)
    results = {}
    for scenario in ("real", "spurious"):
        pvals = np.array(
            Parallel(n_jobs=-1, prefer="threads")(
                delayed(_trial)(scenario, int(seed)) for seed in seeds
            )
        )
        results[scenario] = {
            "AAFT": pvals[:, 0],
            "Random permutation": pvals[:, 1],
        }
    return results


def counts_from_results(results):
    return {
        scenario: {
            method: int(np.sum(results[scenario][method] < ALPHA))
            for method in METHODS
        }
        for scenario in ("real", "spurious")
    }


def plot_experiment_design(seed=1):
    t = np.arange(120)
    R_real, T_real, D_real = make_data("real", seed=seed)
    R_spur, T_spur, D_spur = make_data("spurious", seed=seed)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.8), sharex=True)
    colors = {"R": "#3578b8", "T": "#d9822b", "D": "#3b3b3b"}
    rows = [
        ("True effect", R_real, T_real, D_real),
        ("No causal link", R_spur, T_spur, D_spur),
    ]
    col_labels = ["R", "T", "D*"]

    for row, (label, R, T, D) in enumerate(rows):
        axes[row, 0].plot(t, R, color=colors["R"], lw=2)
        axes[row, 0].set_ylabel(label, fontsize=11)

        axes[row, 1].plot(t, T, color=colors["T"], lw=2)

        axes[row, 2].plot(t, D, color=colors["D"], lw=2)

    for col, label in enumerate(col_labels):
        axes[0, col].text(
            0.02,
            0.92,
            label,
            transform=axes[0, col].transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
        )

    for ax in axes.ravel():
        ax.axhline(0, color="#cfcfcf", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)

    for ax in axes[-1, :]:
        ax.set_xlabel("time", fontsize=10)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "01_experiment_design.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_rate_bars(counts_by_scenario):
    scenarios = [
        ("real", "Detection", "#2f7ebc"),
        ("spurious", "False positive", "#c24632"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=False)
    for ax, (scenario, ylabel, color) in zip(axes, scenarios):
        counts = [counts_by_scenario[scenario][method] for method in METHODS]
        rates = [count / N_TRIALS for count in counts]
        bars = ax.bar(["AAFT", "Permutation"], rates, color=[color, "#f0a43a"], width=0.58)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(ylabel, fontsize=11)
        if scenario == "spurious":
            ax.axhline(ALPHA, color="#555555", lw=1.2, ls="--")
            ax.text(
                0.02,
                ALPHA,
                "0.05",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=9,
                color="#555555",
            )
        for bar, rate, count in zip(bars, rates, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                rate + 0.035,
                f"{count}/{N_TRIALS}\n({rate:.2f})",
                ha="center",
                va="bottom",
                fontsize=11,
                fontweight="bold",
            )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(axis="x", labelsize=10)
        ax.tick_params(axis="y", labelsize=9)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "02_detection_vs_false_positive_rates.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def _trial_grid(ax, count, color, label):
    xs = np.tile(np.arange(10), 10)
    ys = np.repeat(np.arange(9, -1, -1), 10)
    significant = np.arange(N_TRIALS) < count
    facecolors = np.where(significant, color, "#e8e8e8")
    edgecolors = np.where(significant, "#333333", "#cccccc")

    ax.scatter(xs, ys, s=260, c=facecolors, edgecolors=edgecolors, linewidths=1.0)
    ax.set_aspect("equal")
    ax.set_xlim(-0.8, 9.8)
    ax.set_ylim(-1.4, 9.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_title(label, fontsize=18, fontweight="bold", pad=10)
    ax.text(0.5, -0.08, f"{count} / {N_TRIALS} false alarms",
            transform=ax.transAxes, ha="center", va="top", fontsize=14)


def plot_trial_outcome_grid(counts_by_scenario):
    colors = {"AAFT": "#2f7ebc", "Random permutation": "#f0a43a"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 7),
                             gridspec_kw={"top": 0.82})

    for ax, method in zip(axes, METHODS):
        count = counts_by_scenario["spurious"][method]
        label = "AAFT" if method == "AAFT" else "Random permutation"
        _trial_grid(ax, count, colors[method], label)

    fig.suptitle("No causal link: how often did each surrogate raise a false alarm?",
                 fontsize=13, y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    path = os.path.join(OUT_DIR, "03_false_positive_grid.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_null_example(seed=1):
    R, T, D = make_data("spurious", seed=seed)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.1), sharex=True, sharey=True)
    panels = [(aaft, "AAFT", "#2f7ebc"),
              (shuffle, "Permutation", "#f0a43a")]

    for ax, (fn, title, color) in zip(axes, panels):
        np.random.seed(30_000 + seed)
        real, null, p = null_pvalue(R, T, D, fn, SIGN_IDX, n_surr=300)
        ax.hist(null, bins=30, range=(-1, 1), density=True, color=color,
                alpha=0.72, edgecolor="white")
        ax.axvline(real, color="#c4003b", lw=3)
        ax.set_xlabel("final S score", fontsize=10)
        ax.text(
            0.04,
            0.92,
            f"observed S = {real:.2f}\np = {p:.3f}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=11,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#dddddd", alpha=0.94),
        )
        ax.text(0.98, 0.92, title, transform=ax.transAxes, ha="right", va="top",
                fontsize=12, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
    axes[0].set_ylabel("null density", fontsize=10)
    axes[0].set_xlim(-1, 1)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "04_example_null_baselines.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sine_components(seed=1):
    np.random.seed(seed)
    n = 120
    t = np.arange(n)
    phi_r = np.random.uniform(0, 2 * np.pi)
    phi_t = np.random.uniform(0, 2 * np.pi)
    phi_d = np.random.uniform(0, 2 * np.pi)
    R = np.sin(2 * np.pi * 10 * t / n + phi_r)
    T = np.sin(2 * np.pi * 7 * t / n + phi_t)
    no_link_rate = np.sin(2 * np.pi * 10 * t / n + phi_d)
    true_rate = -R + T

    panels = [
        ("R", R, "#3578b8"),
        ("T", T, "#d9822b"),
        ("-R + T", true_rate, "#3b3b3b"),
        ("R", R, "#3578b8"),
        ("T", T, "#d9822b"),
        ("independent", no_link_rate, "#3b3b3b"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 5.6), sharex=True)
    for ax, (label, y, color) in zip(axes.ravel(), panels):
        ax.plot(t, y, color=color, lw=2.2)
        ax.axhline(0, color="#cfcfcf", lw=0.8)
        ax.text(0.03, 0.88, label, transform=ax.transAxes,
                ha="left", va="top", fontsize=13, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.set_ylim(-2.15 if label == "-R + T" else -1.15,
                    2.15 if label == "-R + T" else 1.15)

    axes[0, 0].set_ylabel("True effect", fontsize=11)
    axes[1, 0].set_ylabel("No causal link", fontsize=11)
    for ax in axes[-1, :]:
        ax.set_xlabel("time", fontsize=10)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "06_sine_components.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_synthetic_data_curves(seed=1):
    t = np.arange(120)
    R_real, T_real, D_real = make_data("real", seed=seed)
    R_spur, T_spur, D_spur = make_data("spurious", seed=seed)
    rate_real = np.gradient(D_real)
    rate_spur = np.gradient(D_spur)

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.8), sharex=True)
    rows = [
        (R_real, T_real, rate_real, D_real),
        (R_spur, T_spur, rate_spur, D_spur),
    ]
    labels = ["R", "T", "dD*/dt", "D*"]
    colors = ["#3578b8", "#d9822b", "#3b3b3b", "#3b3b3b"]

    for row, (R, T, rate, D) in enumerate(rows):
        for col, y in enumerate((R, T, rate, D)):
            axes[row, col].plot(t, y, color=colors[col], lw=2.0)

    for col, label in enumerate(labels):
        axes[0, col].text(0.03, 0.88, label, transform=axes[0, col].transAxes,
                          fontsize=12, fontweight="bold", va="top")

    axes[0, 0].set_ylabel("True effect", fontsize=11)
    axes[1, 0].set_ylabel("No causal link", fontsize=11)

    for ax in axes.ravel():
        ax.axhline(0, color="#cfcfcf", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
    for ax in axes[-1, :]:
        ax.set_xlabel("time", fontsize=10)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "07_synthetic_data_curves.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_surrogate_input_examples(seed=4):
    R, T, _ = make_data("spurious", seed=seed)
    t = np.arange(len(R))

    np.random.seed(seed + 1_000)
    R_aaft = aaft(R)
    T_aaft = aaft(T)

    np.random.seed(seed + 2_000)
    R_perm = shuffle(R)
    T_perm = shuffle(T)

    def clean_axis(ax):
        ax.axhline(0, color="#d0d0d0", lw=0.8)
        ax.set_ylim(-1.15, 1.15)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)

    rows = [
        ("Rain R", R, R_aaft, R_perm, "#3578b8"),
        ("Temp T", T, T_aaft, T_perm, "#d9822b"),
    ]
    col_labels = ["Original", "AAFT", "Random perm."]
    col_data = [
        [R, T],
        [R_aaft, T_aaft],
        [R_perm, T_perm],
    ]

    # ── Combined figure ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True, sharey=True)
    for row, (row_label, original, aaft_surr, perm_surr, color) in enumerate(rows):
        for col, (series, lw, alpha) in enumerate([
            (original,  2.2, 1.0),
            (aaft_surr, 2.2, 1.0),
            (perm_surr, 1.2, 0.75),
        ]):
            ax = axes[row, col]
            ax.plot(t, series, color=color, lw=lw, alpha=alpha)
            clean_axis(ax)
        axes[row, 0].set_ylabel(row_label, fontsize=13)

    for col, label in enumerate(col_labels):
        axes[0, col].text(0.03, 0.88, label, transform=axes[0, col].transAxes,
                          ha="left", va="top", fontsize=14, fontweight="bold")
    for ax in axes[-1, :]:
        ax.set_xlabel("time", fontsize=11)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "08_surrogate_input_examples.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── One figure per column (slide-ready) ───────────────────────────────────
    col_paths = []
    for col_idx, (label, col_series) in enumerate(zip(col_labels, col_data)):
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for row, ((row_label, _, _, _, color), series) in enumerate(
            zip(rows, col_series)
        ):
            lw    = 1.2 if col_idx == 2 else 2.2
            alpha = 0.75 if col_idx == 2 else 1.0
            axes[row].plot(t, series, color=color, lw=lw, alpha=alpha)
            clean_axis(axes[row])
            axes[row].set_ylabel(row_label, fontsize=14)

        axes[0].set_title(label, fontsize=17, fontweight="bold", pad=10)
        axes[-1].set_xlabel("time", fontsize=12)
        fig.tight_layout()
        slug = label.lower().replace(" ", "_").replace(".", "")
        col_path = os.path.join(OUT_DIR, f"08_{col_idx+1}_{slug}.png")
        fig.savefig(col_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        col_paths.append(col_path)

    return path


def _normalized_spectrum(x):
    power = np.abs(np.fft.rfft(x)) ** 2
    power[0] = 0.0
    total = power.sum()
    if total > 0:
        power = power / total
    return np.fft.rfftfreq(len(x), d=1.0), power


def plot_surrogate_input_spectra(seed=4):
    R, T, _ = make_data("spurious", seed=seed)

    np.random.seed(seed + 1_000)
    R_aaft = aaft(R)
    T_aaft = aaft(T)

    np.random.seed(seed + 2_000)
    R_perm = shuffle(R)
    T_perm = shuffle(T)

    rows = [
        ("Rain R", R, R_aaft, R_perm, "#3578b8"),
        ("Temp T", T, T_aaft, T_perm, "#d9822b"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True)
    for ax, (row_label, original, aaft_surr, perm_surr, color) in zip(axes, rows):
        freq, original_power = _normalized_spectrum(original)
        _, aaft_power = _normalized_spectrum(aaft_surr)
        _, perm_power = _normalized_spectrum(perm_surr)

        freq = freq[1:31]
        ax.plot(freq, original_power[1:31], color="#b8b8b8", lw=6.0,
                alpha=0.8, solid_capstyle="round", label="Original")
        ax.plot(freq, aaft_power[1:31], color=color, lw=2.8, ls="--",
                solid_capstyle="round", label="AAFT")
        ax.plot(freq, perm_power[1:31], color="#4c4c4c", lw=2.2, ls=":",
                label="Random perm.")
        ax.set_title(row_label, fontsize=12)
        ax.set_xlabel("frequency", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
        ax.legend(frameon=False, fontsize=9)
    axes[0].set_ylabel("normalized power", fontsize=10)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, "09_surrogate_input_spectra.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_takeaway():
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    ax.axis("off")

    left_x, mid_x, right_x = 0.08, 0.50, 0.92
    y = 0.52
    box = dict(boxstyle="round,pad=0.55", fc="white", ec="#cccccc", lw=1.5)

    ax.text(left_x, y, "Synthetic data", ha="center", va="center", fontsize=15, fontweight="bold", bbox=box)
    ax.text(mid_x, y, "Surrogate null", ha="center", va="center", fontsize=15, fontweight="bold", bbox=box)
    ax.text(right_x, y, "Question answered", ha="center", va="center", fontsize=15, fontweight="bold", bbox=box)

    for x1, x2 in [(left_x + 0.12, mid_x - 0.12), (mid_x + 0.12, right_x - 0.14)]:
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=22, lw=2, color="#666666"))

    ax.text(
        left_x,
        0.21,
        "True effect:\n-R + T + noise\n\nNo causal link:\nseasonal wave + noise",
        ha="center",
        va="center",
        fontsize=12,
    )
    ax.text(
        mid_x,
        0.21,
        "AAFT:\npreserves spectrum\n\nRandom permutation:\ndestroys temporal structure",
        ha="center",
        va="center",
        fontsize=12,
    )
    ax.text(
        right_x,
        0.21,
        "Power:\ndo we detect real regulation?\n\nSpecificity:\ndo we avoid seasonal false positives?",
        ha="center",
        va="center",
        fontsize=12,
    )
    ax.text(
        0.50,
        0.89,
        "Main takeaway: AAFT is not more powerful here; it is more specific.",
        ha="center",
        va="center",
        fontsize=17,
        fontweight="bold",
        color="#222222",
    )

    path = os.path.join(OUT_DIR, "05_takeaway_flow.png")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute the 100x100 surrogate trials instead of using the reported counts.",
    )
    args = parser.parse_args()

    _ensure_outdir()
    paths = [plot_experiment_design()]
    if args.recompute:
        results = run_trials()
        counts = counts_from_results(results)
    else:
        counts = REPORTED_COUNTS
    paths.append(plot_rate_bars(counts))
    paths.append(plot_trial_outcome_grid(counts))
    paths.append(plot_null_example())
    paths.append(plot_takeaway())
    paths.append(plot_sine_components())
    paths.append(plot_synthetic_data_curves())
    paths.append(plot_surrogate_input_examples())
    paths.append(plot_surrogate_input_spectra())

    print("Saved slide visuals:")
    for path in paths:
        print(f"  {path}")
    print("\nObserved rejection counts at p < 0.05:")
    for scenario in ("real", "spurious"):
        for method in METHODS:
            count = counts[scenario][method]
            print(f"  {scenario:9s} {method:18s}: {count}/{N_TRIALS}")


if __name__ == "__main__":
    main()
