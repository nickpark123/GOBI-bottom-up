"""
Simple synthetic comparison: AAFT vs random-shuffle surrogates for GOBI.

One question: which null is better behaved?

GOBI regulates the RATE OF CHANGE of the target (f = dD*/dt = np.gradient).
So we build the relationship on the derivative and integrate to get D*.

Two scenarios, both with seasonal R and T:
  REAL      dD*/dt = -R + T            R and T truly drive D*  -> should detect
  SPURIOUS  dD*/dt = own annual wave   D* shares the seasonal cycle of R and T
                                       but is NOT caused by them -> should NOT detect

Why the methods differ:
  Random shuffle destroys the seasonal cycle, so its surrogate scores collapse
  toward 0. Any seasonal alignment then looks "significant" -> false positives
  in the SPURIOUS case.
  AAFT keeps the seasonal cycle (random phase), so its null already contains
  seasonal coincidences -> only regulation BEYOND generic seasonality counts.

Outputs:
  figures/synthetic_spurious.png   one example: AAFT null vs shuffle null
  printed table: detection rate (REAL) and false-positive rate (SPURIOUS)
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from general_inference import compute_RDS_bottomup

SIGN_LABELS = ["(+,+)", "(+,-)", "(-,+)", "(-,-)"]
SIGN_SLUGS  = ["pos_pos", "pos_neg", "neg_pos", "neg_neg"]
ALPHA = 0.05


# -- helpers --------------------------------------------------------------------

def gobi(R, T, D_star, sign_idx):
    S, _ = compute_RDS_bottomup([R, T], D_star, 1.0, type_self=0, k_min=10)
    return float(S[sign_idx, -1])


def aaft(x, n_iter=100):
    """IAAFT surrogate: keep amplitude distribution + power spectrum, random phase."""
    x = np.asarray(x, float); n = len(x)
    xs = np.sort(x); mag = np.abs(np.fft.rfft(x))
    s = np.fft.irfft(mag * np.exp(1j * np.random.uniform(0, 2 * np.pi, len(mag))), n=n)
    for _ in range(n_iter):
        s = np.fft.irfft(mag * np.exp(1j * np.angle(np.fft.rfft(s))), n=n)
        s = xs[np.argsort(np.argsort(s))]
    return s


def shuffle(x):
    return np.random.permutation(np.asarray(x, float))


def make_data(scenario, snr=3.0, snr_drivers=None, n=120, seed=None, sign_idx=2,
              nonlinear=False, scaled_cubic=False):
    """dD*/dt is the regulated quantity; D* is its integral.
       REAL: dD*/dt matches the sign_idx regulation type.
         nonlinear=False, scaled_cubic=False: deriv = r_sign*R + t_sign*T
         nonlinear=True:                      deriv = r_sign*R^3 + t_sign*T^3
         scaled_cubic=True:                   deriv = 0.5*r_sign*R + t_sign*T^3
       SPURIOUS: dD*/dt is an independent wave at freq=3 (coprime with R=10, T=7).
       snr_drivers: if set, adds noise to R and T at this SNR level (None = noiseless).
    """
    if seed is not None:
        np.random.seed(seed)
    t = np.arange(n)
    R = np.sin(2 * np.pi * 10 * t / n + np.random.uniform(0, 2 * np.pi))
    T = np.sin(2 * np.pi *  7 * t / n + np.random.uniform(0, 2 * np.pi))
    if snr_drivers is not None:
        R = R + np.random.randn(n) * R.std() / snr_drivers
        T = T + np.random.randn(n) * T.std() / snr_drivers
    if scenario == "real":
        r_sign = +1 if sign_idx in (0, 1) else -1
        t_sign = +1 if sign_idx in (0, 2) else -1
        if scaled_cubic:
            deriv = 0.5 * r_sign * R + t_sign * T**3
        elif nonlinear:
            deriv = r_sign * R**3 + t_sign * T**3
        else:
            deriv = r_sign * R + t_sign * T
    else:
        deriv = np.sin(2 * np.pi * 3 * t / n + np.random.uniform(0, 2 * np.pi))
    noise  = np.random.randn(n) * deriv.std() / snr
    D_star = np.cumsum(deriv + noise) * 1.0
    return R, T, D_star


MODES = ["both", "rain", "temp"]   # which cause(s) to shuffle


def null_pvalue(R, T, D_star, surr_fn, sign_idx, n_surr=200, mode="both"):
    """
    mode: 'both'  shuffle R and T
          'rain'  shuffle R only, keep real T
          'temp'  shuffle T only, keep real R
    """
    real = gobi(R, T, D_star, sign_idx)

    def _one(_):
        return gobi(surr_fn(R) if mode in ("both", "rain") else R,
                    surr_fn(T) if mode in ("both", "temp") else T,
                    D_star, sign_idx)

    null = np.array([_one(i) for i in range(n_surr)])
    p = (1 + int(np.sum(null >= real))) / (1 + n_surr)
    return real, null, p


# -- one example figure ---------------------------------------------------------

def example_figure(n_surr=300, seed=1, out="figures/synthetic_no_effect.png"):
    """Spurious dataset: 3 shuffle modes × 2 methods — show AAFT vs random shuffle."""
    R, T, D = make_data("spurious", seed=seed)
    si = 2

    mode_labels = {"both": "Shuffle both", "rain": "Shuffle rain only", "temp": "Shuffle temp only"}
    methods = [(aaft, "AAFT", "steelblue"), (shuffle, "Random shuffle", "darkorange")]

    fig, axes = plt.subplots(len(MODES), 2, figsize=(12, 4.5 * len(MODES)),
                             sharex=True, sharey=True)
    for row, mode in enumerate(MODES):
        for col, (fn, name, color) in enumerate(methods):
            ax = axes[row, col]
            real, null, p = null_pvalue(R, T, D, fn, si, n_surr, mode=mode)
            ax.hist(null, bins=30, range=(-1, 1), density=True, color=color,
                    alpha=0.6, edgecolor="white", label="null")
            ax.axvline(real, color="crimson", lw=2.5, label=f"real S, p = {p:.3f}")
            ax.set_title(f"{name} — {mode_labels[mode]}", fontsize=11)
            ax.set_xlabel("S score"); ax.set_xlim(-1, 1); ax.legend(fontsize=9)
        axes[row, 0].set_ylabel("density")

    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"Saved -> {out}")


# -- surrogate overlay: original vs surrogate for passing and failing trials ----

def plot_noisy_signals(snr_drivers, seed=0,
                       out_dir="figures/synthetic_slide_visuals"):
    """Show clean vs noisy R and T side by side."""
    os.makedirs(out_dir, exist_ok=True)
    t = np.arange(120)
    np.random.seed(seed)
    R_clean, T_clean, _ = make_data("real", seed=seed, snr_drivers=None)
    R_noisy, T_noisy, _ = make_data("real", seed=seed, snr_drivers=snr_drivers)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, clean, noisy, name, color in zip(
        axes,
        [R_clean, T_clean], [R_noisy, T_noisy],
        ["Rain R", "Temp T"], ["#3578b8", "#d9822b"]
    ):
        ax.plot(t, clean, color=color, lw=2, label="Clean (noiseless)")
        ax.plot(t, noisy, color=color, lw=1.2, alpha=0.6, ls="--",
                label=f"Noisy (SNR={snr_drivers})")
        ax.set_ylabel(name, fontsize=11)
        ax.legend(fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[-1].set_xlabel("time", fontsize=11)
    fig.suptitle(f"Effect of driver noise (SNR={snr_drivers})", fontsize=13)
    plt.tight_layout()
    out = os.path.join(out_dir, f"noisy_signals_snr{snr_drivers}.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_surrogate_overlay(n_surr=150, n_search=40, snr_drivers=None,
                           out_dir="figures/synthetic_slide_visuals"):
    """
    For rain-only and temp-only shuffles, find 2 trials where AAFT passes
    (p < 0.05) and 2 where it fails (p > 0.05). For each trial, overlay the
    original signal with its AAFT surrogate (one figure) and random surrogate
    (separate figure), both showing their own correct p-values.
    """
    os.makedirs(out_dir, exist_ok=True)
    si = 2
    t  = np.arange(120)
    snr_tag = f"_snr{snr_drivers}" if snr_drivers is not None else ""

    for mode in ("rain", "temp"):
        var_name = "Rain R" if mode == "rain" else "Temp T"
        color    = "#3578b8" if mode == "rain" else "#d9822b"

        passed, failed = [], []
        for seed in range(n_search):
            R, T, D = make_data("real", seed=seed, snr_drivers=snr_drivers)
            x = R if mode == "rain" else T

            _, _, p_a = null_pvalue(R, T, D, aaft,    si, n_surr, mode=mode)
            _, _, p_s = null_pvalue(R, T, D, shuffle, si, n_surr, mode=mode)

            np.random.seed(seed + 5000)
            x_aaft = aaft(x)
            np.random.seed(seed + 6000)
            x_rand = shuffle(x)

            entry = (x, x_aaft, x_rand, p_a, p_s)
            if p_a < ALPHA and len(passed) < 2:
                passed.append(entry)
            elif p_a >= ALPHA and len(failed) < 2:
                failed.append(entry)
            if len(passed) == 2 and len(failed) == 2:
                break

        # build flat list of (label, entry) so we skip empty groups cleanly
        panels = []
        for outcome_label, group in [("Pass (AAFT p < 0.05)", passed),
                                      ("Fail (AAFT p > 0.05)", failed)]:
            for entry in group:
                panels.append((outcome_label, entry))

        if not panels:
            print(f"  No examples found for {mode}, skipping overlay.")
            continue

        for method_name, surr_color, get_surr in [
            ("AAFT",           "steelblue",  lambda e: e[1]),
            ("Random shuffle", "darkorange", lambda e: e[2]),
        ]:
            n_panels = len(panels)
            fig, axes = plt.subplots(n_panels, 1, figsize=(10, 3.5 * n_panels), sharex=True)
            if n_panels == 1:
                axes = [axes]

            for ax, (outcome_label, entry) in zip(axes, panels):
                x, x_aaft, x_rand, p_a, p_s = entry
                p = p_a if method_name == "AAFT" else p_s
                x_surr = get_surr(entry)

                ax.plot(t, x,      color=color,      lw=2,   label="Original",  zorder=3)
                ax.plot(t, x_surr, color=surr_color, lw=1.5, alpha=0.8,
                        ls="--", label=f"{method_name} surrogate")
                ax.set_ylabel(var_name, fontsize=10)
                ax.set_title(f"{outcome_label}  |  p = {p:.3f}", fontsize=10)
                ax.legend(fontsize=8)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)

            axes[-1].set_xlabel("time", fontsize=10)
            fig.suptitle(f"{method_name}: original vs surrogate, shuffle {mode} only",
                         fontsize=13)
            plt.tight_layout()
            slug = method_name.lower().replace(" ", "_")
            out = os.path.join(out_dir, f"surrogate_overlay_{mode}_{slug}{snr_tag}.png")
            fig.savefig(out, dpi=180, bbox_inches="tight")
            plt.close(fig)
            print(f"Saved -> {out}")


# -- failed detection examples (AAFT single-variable) --------------------------

def plot_aaft_single_var_failures(n_surr=300, n_search=30,
                                  out_dir="figures/synthetic_slide_visuals"):
    """
    For rain-only and temp-only shuffles on the REAL scenario, find 3 trials
    where AAFT fails (p > 0.05) and show AAFT vs random shuffle side by side.
    """
    os.makedirs(out_dir, exist_ok=True)
    si = 2

    for mode in ("rain", "temp"):
        examples = []
        for seed in range(n_search):
            R, T, D = make_data("real", seed=seed)
            real, null_a, p_a = null_pvalue(R, T, D, aaft,    si, n_surr, mode=mode)
            _,    null_s, p_s = null_pvalue(R, T, D, shuffle, si, n_surr, mode=mode)
            if p_a > ALPHA:
                examples.append((real, null_a, p_a, null_s, p_s))
            if len(examples) == 3:
                break

        n_ex = len(examples)
        fig, axes = plt.subplots(2, n_ex, figsize=(6 * n_ex, 8), sharey=False)

        row_labels = ["AAFT", "Random shuffle"]

        for col, (real, null_a, p_a, null_s, p_s) in enumerate(examples):
            for row, (null, p, color) in enumerate([
                (null_a, p_a, "steelblue"),
                (null_s, p_s, "darkorange"),
            ]):
                ax = axes[row, col]
                ax.hist(null, bins=30, range=(-1, 1), density=False,
                        color=color, alpha=0.5, edgecolor="white")
                ax.axvline(real, color="crimson", lw=2.5,
                           label=f"real S = {real:.2f}\np = {p:.3f}")
                ax.set_xlabel("final S(k)", fontsize=11)
                ax.set_ylabel("count", fontsize=11)
                ax.legend(fontsize=10)
                ax.set_xlim(-1, 1)
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                if col == 0:
                    ax.set_title(row_labels[row], fontsize=12, fontweight="bold", loc="left")

        fig.suptitle(f"AAFT vs random shuffle, shuffle {mode} only",
                     fontsize=13, y=1.01)
        plt.tight_layout()
        out = os.path.join(out_dir, f"aaft_{mode}_only_failures.png")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved -> {out}")


# -- rate table over many trials ------------------------------------------------

def _trial(scenario, n_surr, seed, snr_drivers=None, sign_idx=2, nonlinear=False,
           scaled_cubic=False):
    R, T, D = make_data(scenario, seed=seed, snr_drivers=snr_drivers,
                        sign_idx=sign_idx, nonlinear=nonlinear, scaled_cubic=scaled_cubic)
    results = {}
    real_s = gobi(R, T, D, sign_idx)
    for mode in MODES:
        _, _, p_a = null_pvalue(R, T, D, aaft,    sign_idx, n_surr, mode=mode)
        _, _, p_s = null_pvalue(R, T, D, shuffle, sign_idx, n_surr, mode=mode)
        results[mode] = (p_a, p_s)
    results["real_s"] = real_s
    return results


def rate_table(n_trials=100, n_surr=150, snr_drivers=None,
               out="figures/synthetic_slide_visuals/rate_table.txt"):
    label = f"snr_drivers={snr_drivers}" if snr_drivers is not None else "noiseless drivers"
    rows = []
    for scenario, should in [("real", "detect"), ("spurious", f"~{ALPHA}")]:
        print(f"  [{scenario}] running {n_trials} trials...", flush=True)
        res = Parallel(n_jobs=-1, verbose=5)(
            delayed(_trial)(scenario, n_surr, 100 + j, snr_drivers) for j in range(n_trials))
        for mode in MODES:
            ra = np.mean([r[mode][0] < ALPHA for r in res])
            rs = np.mean([r[mode][1] < ALPHA for r in res])
            rows.append((scenario, mode, should, ra, rs))

    header = f"{'scenario':<12}{'mode':<8}{'should':<14}{'AAFT':>6}{'shuffle':>9}"
    lines = [f"Rejection rate at p < {ALPHA}  ({n_trials} datasets, {n_surr} surrogates)  [{label}]\n",
             header]
    for scenario, mode, should, ra, rs in rows:
        lines.append(f"{scenario:<12}{mode:<8}{should:<14}{ra:>6.2f}{rs:>9.2f}")

    output = "\n".join(lines) + "\n"
    print(output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(output)
    print(f"Saved -> {out}")


# -- noise sweep plots ----------------------------------------------------------
import pickle

NOISE_LEVELS = [
    (None, "Noiseless"),
    (5,    "SNR=5"),
    (3,    "SNR=3"),
]


def _run_condition(snr_drivers, n_trials, n_surr, sign_idx=2, nonlinear=False,
                   scaled_cubic=False):
    results = {}
    for scenario in ("real", "spurious"):
        res = Parallel(n_jobs=-1, verbose=0)(
            delayed(_trial)(scenario, n_surr, 100 + j, snr_drivers, sign_idx,
                            nonlinear, scaled_cubic)
            for j in range(n_trials))
        results[scenario] = res
    return results


def noise_sweep_lineplot(all_results, n_trials, n_surr,
                         out="figures/synthetic_slide_visuals/noise_sweep_rates.png"):
    """
    Detection rate (solid) and false alarm rate (dashed) vs noise level.
    One subplot per shuffle mode. AAFT=blue, shuffle=orange.
    """
    os.makedirs(os.path.dirname(out), exist_ok=True)

    x_labels = [label for _, label in NOISE_LEVELS]
    x        = np.arange(len(NOISE_LEVELS))
    mode_titles = {"both": "Both", "rain": "Rain only", "temp": "Temp only"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    for ax, mode in zip(axes, MODES):
        for col_idx, color, name in [
            (0, "steelblue",  "AAFT"),
            (1, "darkorange", "Shuffle"),
        ]:
            detect = [np.mean([r[mode][col_idx] < ALPHA for r in all_results[snr]["real"]])
                      for snr, _ in NOISE_LEVELS]
            falarm = [np.mean([r[mode][col_idx] < ALPHA for r in all_results[snr]["spurious"]])
                      for snr, _ in NOISE_LEVELS]

            ax.plot(x, detect, color=color, lw=2.2, marker="o", ms=7,
                    label=f"{name} detect")
            ax.plot(x, falarm, color=color, lw=1.5, marker="s", ms=6,
                    ls="--", alpha=0.7, label=f"{name} false alarm")

        ax.axhline(ALPHA, color="gray", lw=1, ls=":", label=f"α={ALPHA}")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel("Noise level", fontsize=11)
        ax.set_ylim(-0.05, 1.08)
        ax.set_title(mode_titles[mode], fontsize=12)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Rate", fontsize=11)
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Detection vs false alarm rate  ({n_trials} trials, {n_surr} surrogates)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def _barplot_row(all_results, scenario, row_label, n_trials, n_surr, out):
    """Single-row bar chart for one scenario (detection or false alarm)."""
    os.makedirs(os.path.dirname(out), exist_ok=True)

    x_labels    = [label for _, label in NOISE_LEVELS]
    mode_titles = {"both": "Both", "rain": "Rain only", "temp": "Temp only"}
    methods     = [(0, "steelblue", "AAFT"), (1, "darkorange", "Shuffle")]
    width = 0.3
    x     = np.arange(len(NOISE_LEVELS))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    for col, mode in enumerate(MODES):
        ax = axes[col]
        for i, (col_idx, color, name) in enumerate(methods):
            rates = [np.mean([r[mode][col_idx] < ALPHA for r in all_results[snr][scenario]])
                     for snr, _ in NOISE_LEVELS]
            offset = (i - 0.5) * width
            bars = ax.bar(x + offset, rates, width, color=color, alpha=0.8, label=name)

            # mark zero bars with a line at the base
            for bar, rate in zip(bars, rates):
                if rate == 0.0:
                    ax.plot([bar.get_x(), bar.get_x() + bar.get_width()],
                            [0, 0], color=color, lw=2.5, solid_capstyle="round")

        ax.axhline(ALPHA, color="gray", lw=1, ls="--", label=f"α={ALPHA}")
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_title(mode_titles[mode], fontsize=12)
        ax.set_xlabel("Noise level", fontsize=11)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel(row_label, fontsize=11)
    axes[0].legend(fontsize=9)
    fig.suptitle(f"{row_label}  ({n_trials} trials, {n_surr} surrogates)", fontsize=13)
    plt.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def noise_sweep_barplot(all_results, n_trials, n_surr,
                        out="figures/synthetic_slide_visuals/noise_sweep_barplot.png"):
    base = out.replace(".png", "")
    _barplot_row(all_results, "real",     "Detection rate",  n_trials, n_surr,
                 f"{base}_detection.png")
    _barplot_row(all_results, "spurious", "False alarm rate", n_trials, n_surr,
                 f"{base}_falsealarm.png")


def sign_selectivity_barplot(results_by_sign, n_trials, n_surr,
                              out="figures/synthetic_slide_visuals/sign_selectivity.png"):
    """
    Bar chart showing detection rate for each sign type (noiseless, both-shuffle).
    Only (-,+) should detect for D*=-R+T — demonstrates GOBI selectivity.
    """
    os.makedirs(os.path.dirname(out), exist_ok=True)
    signs = list(results_by_sign.keys())
    x = np.arange(len(signs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (col_idx, color, name) in enumerate([
        (0, "steelblue",  "AAFT"),
        (1, "darkorange", "Random shuffle"),
    ]):
        detect = [np.mean([r["both"][col_idx] < ALPHA
                           for r in results_by_sign[si][None]["real"]])
                  for si in signs]
        falarm = [np.mean([r["both"][col_idx] < ALPHA
                           for r in results_by_sign[si][None]["spurious"]])
                  for si in signs]
        ax.bar(x + (i - 0.5) * width, detect, width, color=color, alpha=0.85,
               label=f"{name} — detection")
        ax.bar(x + (i - 0.5) * width, falarm, width, color=color, alpha=0.3,
               edgecolor=color, linewidth=1.2)

    ax.axhline(ALPHA, color="gray", lw=1, ls="--", label=f"α = {ALPHA} (false alarm target)")
    ax.set_xticks(x)
    ax.set_xticklabels([SIGN_LABELS[si] for si in signs], fontsize=12)
    ax.set_xlabel("Regulation type tested", fontsize=12)
    ax.set_ylabel("Rate", fontsize=12)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Detection rate per sign type (each tested with matching ground truth)\n"
                 f"{n_trials} trials, {n_surr} surrogates, noiseless", fontsize=12)
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def _save_rate_table(res, out, n_trials, n_surr, label):
    rows = []
    for scenario, should in [("real", "detect"), ("spurious", f"~{ALPHA}")]:
        for mode in MODES:
            ra = np.mean([r[mode][0] < ALPHA for r in res[scenario]])
            rs = np.mean([r[mode][1] < ALPHA for r in res[scenario]])
            rows.append((scenario, mode, should, ra, rs))
    header = f"{'scenario':<12}{'mode':<8}{'should':<14}{'AAFT':>6}{'shuffle':>9}"
    lines  = [f"Rejection rate at p < {ALPHA}  ({n_trials} datasets, {n_surr} surrogates)  [{label}]\n",
              header]
    for scenario, mode, should, ra, rs in rows:
        lines.append(f"{scenario:<12}{mode:<8}{should:<14}{ra:>6.2f}{rs:>9.2f}")
    output = "\n".join(lines) + "\n"
    print(output)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(output)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.set_start_method("fork", force=True)
    N_TRIALS, N_SURR = 100, 150
    CONDITIONS = [
        (None, "noiseless"),
        (5,    "noisy_snr5"),
        (3,    "noisy_snr3"),
    ]

    # CLI:
    #   python synthetic_test.py 0 1 2 3     -> run these sign indices (linear)
    #   python synthetic_test.py nonlinear   -> run sign 2 with D*=-R^3+T^3
    #   python synthetic_test.py scaled_cubic -> run sign 2 with D*=-0.5R+T^3
    args         = sys.argv[1:]
    NONLINEAR    = "nonlinear" in args
    SCALED_CUBIC = "scaled_cubic" in args
    sign_args    = [a for a in args if a not in ("nonlinear", "scaled_cubic")]

    ALL_SIGNS = [int(a) for a in sign_args] if sign_args else [2]
    if SCALED_CUBIC:
        BASE = "figures/synthetic_slide_visuals_scaled_cubic"
    elif NONLINEAR:
        BASE = "figures/synthetic_slide_visuals_nonlinear"
    else:
        BASE = "figures/synthetic_slide_visuals"

    if SCALED_CUBIC:
        eq_label = "D* = -0.5R+T³ (scaled cubic)"
    elif NONLINEAR:
        eq_label = "D* = -R³+T³ (nonlinear)"
    else:
        eq_label = "D* = -R+T (linear)"
    n_signs  = len(ALL_SIGNS)
    mode_str = "Scaled cubic" if SCALED_CUBIC else ("Nonlinear" if NONLINEAR else "Linear")
    print(f"{mode_str} mode  |  {eq_label}")
    print(f"Running {n_signs} sign(s) x {len(CONDITIONS)} noise levels x {N_TRIALS} trials")
    print(f"{'Sign':<8} {'Noise':<12} {'Status'}")
    print("-" * 36)

    example_figure(out=f"{BASE}/synthetic_no_effect.png")
    for snr, _ in NOISE_LEVELS[1:]:
        plot_noisy_signals(snr_drivers=snr, out_dir=BASE)

    results_by_sign = {}

    for i, sign_idx in enumerate(ALL_SIGNS):
        sign_label = SIGN_LABELS[sign_idx]
        slug       = SIGN_SLUGS[sign_idx]
        sign_dir   = f"{BASE}/{slug}"
        cache_file = f"{BASE}/all_results_cache_{slug}.pkl"

        if os.path.exists(cache_file):
            print(f"{sign_label:<8} {'(cached)':<12} loading...", flush=True)
            with open(cache_file, "rb") as f:
                all_results = pickle.load(f)
        else:
            all_results = {}
            for snr, snr_dir in CONDITIONS:
                snr_label = f"SNR={snr}" if snr else "noiseless"
                out_dir   = f"{sign_dir}/{snr_dir}"
                print(f"{sign_label:<8} {snr_label:<12} running...", end="", flush=True)

                if sign_idx == 2 and not NONLINEAR and not SCALED_CUBIC:
                    plot_surrogate_overlay(snr_drivers=snr, out_dir=out_dir)

                res = _run_condition(snr, N_TRIALS, N_SURR,
                                     sign_idx=sign_idx, nonlinear=NONLINEAR,
                                     scaled_cubic=SCALED_CUBIC)
                all_results[snr] = res

                noise_std = 0.0 if snr is None else round(0.707 / snr, 3)
                tbl = "rate_table.txt" if snr is None else f"rate_table_snr{snr}.txt"
                _save_rate_table(res, os.path.join(out_dir, tbl), N_TRIALS, N_SURR,
                                 f"sign={sign_label}, noise_std={noise_std}, eq={eq_label}")
                print(" done", flush=True)

            os.makedirs(BASE, exist_ok=True)
            with open(cache_file, "wb") as f:
                pickle.dump(all_results, f)

        results_by_sign[sign_idx] = all_results
        noise_sweep_lineplot(all_results, N_TRIALS, N_SURR,
                             out=f"{sign_dir}/noise_sweep_rates.png")
        noise_sweep_barplot(all_results, N_TRIALS, N_SURR,
                            out=f"{sign_dir}/noise_sweep_barplot.png")
        print(f"{sign_label:<8} {'plots':<12} saved  [{i+1}/{n_signs}]")

    print("-" * 36)
    sign_selectivity_barplot(results_by_sign, N_TRIALS, N_SURR,
                             out=f"{BASE}/sign_selectivity.png")
    print("Done.")
