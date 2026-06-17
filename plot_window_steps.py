"""
Step-by-step window detection PNGs for presentation.
Produces 3 PNGs showing the progression:
  1. S(k) curve with steepest point marked (no window)
  2. Walk left/right from peak until S stops rising
  3. Buffer added → final window
All match surrogate_region_5_window.png style.
"""
import numpy as np
import matplotlib.pyplot as plt

RDS_PATH  = "inference_outputs_delayed/timeseries_region_5/tR0_tT0/RDS_dim2.npz"
PAIR_IDX  = 2
SIGN_IDX  = 0
K_MIN     = 120
Z_THRESH  = 2.0
BUFFER    = 20
CUT_MONTH = 10
FIGSIZE   = (12, 4)

data    = np.load(RDS_PATH, allow_pickle=True)
S       = data["S_total_list"]
t_fit   = data["t_fit"]
thres_S = float(data["thres_S"])

S_curve = S[PAIR_IDX, SIGN_IDX, :]
t_axis  = t_fit[K_MIN:]

# ── Reproduce window detection step by step ──
dS   = np.diff(S_curve)
z    = (dS - dS.mean()) / dS.std()
peak = int(np.argmax(z))           # index into dS / S_curve

# walk left
s_start = peak
while s_start > 0 and dS[s_start - 1] > 0:
    s_start -= 1

# walk right
s_end = peak
while s_end < len(dS) - 1 and dS[s_end + 1] > 0:
    s_end += 1

# buffer
s_start_buf = max(0, s_start - BUFFER)
s_end_buf   = min(len(S_curve) - 1, s_end + BUFFER + 1)

# convert s_* (S_curve indices) → t_fit values
t_peak      = t_axis[peak]
t_walk_s    = t_axis[s_start]
t_walk_e    = t_axis[s_end]
t_buf_s     = t_axis[s_start_buf]
t_buf_e     = t_axis[s_end_buf]


def base_plot():
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.plot(t_axis, S_curve, color="steelblue", linewidth=2, label="S(k) (+,+)")
    ax.axhline(thres_S, color="black", linewidth=1, linestyle="--",
               label=f"threshold={thres_S:.2f}")
    ax.set_xlim(CUT_MONTH, t_axis[-1])
    ax.set_xlabel("Time", fontsize=9)
    ax.set_ylabel("S (cumulative)", fontsize=9)
    ax.tick_params(labelsize=8)
    return fig, ax


# ── PNG 1: peak marked, no window ──
fig, ax = base_plot()
ax.set_title("Step 1: find steepest point in S(k)", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
fig.savefig("figures/sk_step1_peak.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved → figures/sk_step1_peak.png")

# ── PNG 2: walk region shaded ──
fig, ax = base_plot()
ax.axvline(t_peak, color="red", linewidth=1.5, linestyle="--", label="steepest rise")
ax.axvspan(t_walk_s, t_walk_e, alpha=0.25, color="steelblue", label="walk left/right\n(while S still rising)")
ax.set_title("Step 2: walk left and right until S stops rising", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
fig.savefig("figures/sk_step2_walk.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved → figures/sk_step2_walk.png")

# ── PNG 3: buffer added → final window ──
fig, ax = base_plot()
ax.axvspan(t_buf_s, t_buf_e, alpha=0.2, color="orange", label="final window\n(+ 2 month buffer)")
ax.axvspan(t_walk_s, t_walk_e, alpha=0.25, color="steelblue", label="walk region")
ax.axvline(t_peak, color="red", linewidth=1.5, linestyle="--", label="steepest rise")
ax.set_title("Step 3: add 2-month buffer on each side", fontsize=10)
ax.legend(fontsize=8, loc="lower right")
plt.tight_layout()
fig.savefig("figures/sk_step3_buffer.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved → figures/sk_step3_buffer.png")
