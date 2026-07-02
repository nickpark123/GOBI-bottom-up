"""
Synthetic Test: Impact of Unobserved Confounders (Humidity) on GOBI Inference.
Generates data with D = -R + T - H + noise.
Test 1: GOBI observes only (R, T)
Test 2: GOBI observes (R, T, H)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from general_inference import compute_RDS_bottomup

# -- Configuration --
ALPHA = 0.05
N_TRIALS = 100
N_SURR = 150

# -- Helper Functions --
def aaft(x, n_iter=100):
    """IAAFT surrogate: keeps amplitude distribution + power spectrum, random phase."""
    x = np.asarray(x, float)
    n = len(x)
    xs = np.sort(x)
    mag = np.abs(np.fft.rfft(x))
    s = np.fft.irfft(mag * np.exp(1j * np.random.uniform(0, 2 * np.pi, len(mag))), n=n)
    for _ in range(n_iter):
        s = np.fft.irfft(mag * np.exp(1j * np.angle(np.fft.rfft(s))), n=n)
        s = xs[np.argsort(np.argsort(s))]
    return s

def make_data(seed=None, snr=3.0):
    """Generates synthetic data where D is driven by R, T, and H."""
    if seed is not None: 
        np.random.seed(seed)
    
    n = 120
    t = np.arange(n)
    
    # Generate R, T, and H with different frequencies
    R = np.sin(2 * np.pi * 10 * t / n + np.random.uniform(0, 2 * np.pi))
    T = np.sin(2 * np.pi * 7 * t / n + np.random.uniform(0, 2 * np.pi))
    H = np.sin(2 * np.pi * 4 * t / n + np.random.uniform(0, 2 * np.pi))
    
    # The Ground Truth Equation: dD*/dt = -R + T - H
    deriv = -R + T - H
    
    # Add noise
    noise = np.random.randn(n) * deriv.std() / snr
    D_star = np.cumsum(deriv + noise)
    
    return R, T, H, D_star

# -- Testing Logic --
def get_pvalue_2var(R, T, D):
    """Test 1: Hide Humidity from the algorithm."""
    sign_idx = 2  # Index 2 in GOBI corresponds to (-, +) for [R, T]
    S_real, _ = compute_RDS_bottomup([R, T], D, 1.0, type_self=0, k_min=10)
    real_score = S_real[sign_idx, -1]
    
    null_scores = []
    for _ in range(N_SURR):
        R_surr = aaft(R)
        T_surr = aaft(T)
        S_null, _ = compute_RDS_bottomup([R_surr, T_surr], D, 1.0, type_self=0, k_min=10)
        null_scores.append(S_null[sign_idx, -1])
        
    p_val = (1 + sum(s >= real_score for s in null_scores)) / (1 + N_SURR)
    return p_val

def get_pvalue_3var(R, T, H, D):
    """Test 2: Provide all variables (Complete Data)."""
    S_real, _ = compute_RDS_bottomup([R, T, H], D, 1.0, type_self=0, k_min=10)
    real_score = np.max(S_real[:, -1]) # Look for the max detection score across all combinations
    
    null_scores = []
    for _ in range(N_SURR):
        R_surr = aaft(R)
        T_surr = aaft(T)
        H_surr = aaft(H)
        S_null, _ = compute_RDS_bottomup([R_surr, T_surr, H_surr], D, 1.0, type_self=0, k_min=10)
        null_scores.append(np.max(S_null[:, -1]))
        
    p_val = (1 + sum(s >= real_score for s in null_scores)) / (1 + N_SURR)
    return p_val

def run_trial(seed):
    R, T, H, D = make_data(seed=seed)
    p1 = get_pvalue_2var(R, T, D)
    p2 = get_pvalue_3var(R, T, H, D)
    return (p1 < ALPHA), (p2 < ALPHA)

# -- Main Execution & Plotting --
if __name__ == "__main__":
    print(f"Running {N_TRIALS} trials (Generating surrogates...). This may take a minute.")
    
    # Run trials in parallel to speed up processing
    results = Parallel(n_jobs=-1, verbose=5)(delayed(run_trial)(i) for i in range(N_TRIALS))
    
    rate_2var = np.mean([r[0] for r in results])
    rate_3var = np.mean([r[1] for r in results])
    
    print(f"\n--- RESULTS ---")
    print(f"Detection Rate (Incomplete Data - Missing H): {rate_2var*100:.1f}%")
    print(f"Detection Rate (Complete Data - H Included): {rate_3var*100:.1f}%")
    
    # --- Generate the Slide 4 Bar Chart ---
    fig, ax = plt.subplots(figsize=(8, 6))
    labels = ['Incomplete Data\n(Only R, T)', 'Complete Data\n(R, T, H)']
    rates = [rate_2var, rate_3var]
    colors = ['#E74C3C', '#2ECC71'] # Red for fail, Green for success
    
    bars = ax.bar(labels, rates, color=colors, width=0.5, alpha=0.85)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Detection Accuracy Rate', fontsize=12)
    ax.set_title('Impact of Unobserved Confounder (Humidity) on GOBI', fontsize=14, pad=20)
    
    # Add percentage labels on top of the bars
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height*100:.0f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),  
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=13, fontweight='bold')
                    
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Save the output
    out_dir = 'figures/synthetic_slide_visuals'
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'slide4_confounder_results.png')
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    print(f"\nSaved Slide 4 chart to -> {out_path}")
