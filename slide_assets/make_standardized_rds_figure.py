"""
Illustrative (synthetic, not real project data) 4-panel figure explaining the
standardized/integrated RDS idea for slides. Deliberately minimal labeling -
axis labels and panel titles only, no explanatory callouts - so the person
presenting narrates it themselves.

Panels:
  A. Real S(k) trajectory + a cloud of surrogate S(k) trajectories
  B. Real trajectory + surrogate mean and +-1 std band (the reference used
     to standardize at each k)
  C. The standardized z(k) curve: (real - surrogate mean) / surrogate std
  D. Cumulative sum of z(k) - the "integrated" statistic - vs. just reading
     the final point

Writes: slide_assets/standardized_rds_explainer.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)

K = np.arange(1, 121)
n = len(K)

# --- synthetic "real" trajectory: builds up then plateaus (a regulation
# effect strengthening as more data accumulates), with a little realistic wobble
real = 0.75 * (1 - np.exp(-K / 35)) + 0.05 * np.sin(K / 6) * np.exp(-K / 80)

# --- synthetic surrogate trajectories: centered near 0, noisy early on,
# settling down as k grows (mirrors how an accumulated average gets less
# noisy with more data) - NO real effect, pure null behavior
N_SURR = 60
surr_std_k = 0.28 * np.exp(-K / 60) + 0.05          # shrinks as k grows
surrogates = np.array([
    np.cumsum(rng.normal(0, 1, n)) / np.sqrt(K) * surr_std_k * 3
    for _ in range(N_SURR)
])
# re-center/rescale so surrogate std at each k matches surr_std_k roughly
surrogates = (surrogates - surrogates.mean(axis=0)) / surrogates.std(axis=0) * surr_std_k

surr_mean_k = surrogates.mean(axis=0)
surr_std_k_actual = surrogates.std(axis=0)

z = (real - surr_mean_k) / surr_std_k_actual
cum_z = np.cumsum(z)

fig, axes = plt.subplots(2, 2, figsize=(11, 8))

# Panel A
ax = axes[0, 0]
for s in surrogates:
    ax.plot(K, s, color="#bbbbbb", linewidth=0.6, alpha=0.6)
ax.plot(K, real, color="#d9433f", linewidth=2.2)
ax.set_title("A. Real trajectory vs surrogate trajectories")
ax.set_xlabel("k (time)")
ax.set_ylabel("S(k)")

# Panel B
ax = axes[0, 1]
ax.fill_between(K, surr_mean_k - surr_std_k_actual, surr_mean_k + surr_std_k_actual,
                 color="#bbbbbb", alpha=0.4)
ax.plot(K, surr_mean_k, color="#555555", linewidth=1.2, linestyle="--")
ax.plot(K, real, color="#d9433f", linewidth=2.2)
ax.set_title("B. Real vs surrogate mean $\\pm$ 1 std")
ax.set_xlabel("k (time)")
ax.set_ylabel("S(k)")

# Panel C
ax = axes[1, 0]
ax.axhline(0, color="#999999", linewidth=0.8)
ax.plot(K, z, color="#3d6fb4", linewidth=2)
ax.set_title("C. Standardized z(k)")
ax.set_xlabel("k (time)")
ax.set_ylabel("z(k)")

# Panel D
ax = axes[1, 1]
ax.plot(K, cum_z, color="#4a9e5c", linewidth=2.2)
ax.scatter([K[-1]], [z[-1]], color="#d9433f", zorder=5, label="old: final point only")
ax.scatter([K[-1]], [cum_z[-1]], color="#4a9e5c", zorder=5, label="new: cumulative sum")
ax.set_title("D. Cumulative sum of z(k)")
ax.set_xlabel("k (time)")
ax.set_ylabel("cumulative z")
ax.legend(fontsize=9, loc="upper left")

plt.tight_layout()
out = "slide_assets/standardized_rds_explainer.png"
fig.savefig(out, dpi=160)
print(f"wrote {out}")
