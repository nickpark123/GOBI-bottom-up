"""
Compact S(k) plot for (+,+) — matches surrogate_region_5_window.png style, no window shading.
Loads pre-computed results — no inference rerun needed.
"""
import numpy as np
import matplotlib.pyplot as plt

RDS_PATH  = "inference_outputs_delayed/timeseries_region_5/tR0_tT0/RDS_dim2.npz"
PAIR_IDX  = 2      # (TMEAN, RAINFALL) → CASES
SIGN_IDX  = 0      # (+,+)
K_MIN     = 120
CUT_MONTH = 30     # skip first ~2.5 years
OUT       = "figures/sk_compressed_region5.png"

data    = np.load(RDS_PATH, allow_pickle=True)
S       = data["S_total_list"]
t_fit   = data["t_fit"]
thres_S = float(data["thres_S"])

S_curve = S[PAIR_IDX, SIGN_IDX, :]
t_axis  = t_fit[K_MIN:]

fig, ax = plt.subplots(figsize=(7, 2.8))

ax.plot(t_axis, S_curve, color="steelblue", linewidth=2, label=f"S(k) (+,+)")
ax.axhline(thres_S, color="black", linewidth=1, linestyle="--",
           label=f"threshold={thres_S:.2f}")

ax.set_xlim(CUT_MONTH, t_axis[-1])
ax.text(0.01, 0.08, "...", transform=ax.transAxes, fontsize=14,
        va="bottom", ha="left", color="steelblue")

ax.set_xlabel("Time", fontsize=9)
ax.set_ylabel("S (cumulative)", fontsize=9)
ax.set_title("region_5: S(k) with detected rise window", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
ax.tick_params(labelsize=8)

plt.tight_layout()
fig.savefig(OUT, dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {OUT}")
