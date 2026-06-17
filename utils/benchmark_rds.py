import numpy as np
import itertools
import time
import matplotlib.pyplot as plt
import general_inference as v1
import general_inference_3 as v3

# load data
DATA_PATH = "processed_data/timeseries_region_1_with_options.npz"
data          = np.load(DATA_PATH, allow_pickle=True)
y_total       = data["y_total"]
time_interval = 1 / len(data["t"])
num_component = int(data["num_component"])
max_D         = int(data["max_D"])
type_self     = data["type_self"]
var_names  = data["var_names"].tolist()
TEMP       = next(i for i, v in enumerate(var_names) if "TMEAN"    in v)
RAINFALL   = next(i for i, v in enumerate(var_names) if "RAINFALL" in v)
HUMIDITY   = next(i for i, v in enumerate(var_names) if "RH"       in v)
DENGUE     = next(i for i, v in enumerate(var_names) if "CASES"    in v)

def build_pairs(D):
    if D == 2:
        causes = [TEMP, RAINFALL]           # humidity excluded at D=2
    else:
        causes = [TEMP, RAINFALL, HUMIDITY] # humidity included at D=3
    return [(combo, DENGUE) for combo in itertools.combinations(causes, D)]

# repeat segments to give parallelism enough work to show a clear difference
y_total_bench = list(y_total) * 10  # 310 segments instead of 31


# v1 run defined here to avoid modifying the original file
def run_v1(y_total, pairs, num_type, time_interval, type_self):
    S = np.zeros((len(pairs), num_type, len(y_total)))
    R = np.zeros((len(pairs), num_type, len(y_total)))
    for i, y_seg in enumerate(y_total):
        y_seg = np.array(y_seg, dtype=float)
        for j, (combo, target) in enumerate(pairs):
            score_list = v1.compute_RDS_general(
                [y_seg[:, c] for c in combo], y_seg[:, target], time_interval, type_self
            )
            for k in range(num_type):
                S[j, k, i], R[j, k, i] = v1.compute_S_R(score_list[:, :, k], 0)
    return S, R


VERSIONS = [
    ("original  (sequential)", run_v1),
    ("fast      (parallel)  ", v3.run),
]

warmup_pairs = build_pairs(2)
for _, fn in VERSIONS:
    fn(y_total, warmup_pairs, 4, time_interval, type_self)

# ==============================
# Benchmark
# ==============================
print(f"Segments: {len(y_total_bench)},  Window: {np.array(y_total[0]).shape}\n")

labels      = [label for label, _ in VERSIONS]
colors      = ["#d9534f", "#5cb85c"]
all_times   = {label: [] for label, _ in VERSIONS}
dims        = list(range(2, max_D + 1))

for D in dims:
    pairs    = build_pairs(D)
    num_type = 2 ** D
    print(f"D={D}  pairs={len(pairs)}  sign types={num_type}")

    times = {}
    for label, fn in VERSIONS:
        t0 = time.perf_counter()
        fn(y_total_bench, pairs, num_type, time_interval, type_self)
        times[label] = time.perf_counter() - t0
        all_times[label].append(times[label])

    baseline = times["original  (sequential)"]
    for label, elapsed in times.items():
        print(f"  {label}: {elapsed:.3f}s  ({baseline / elapsed:.2f}x)")
    print()

# ==============================
# Plot
# ==============================
plot_dims  = dims
plot_idx   = list(range(len(dims)))

seq_label  = "original  (sequential)"
fast_label = "fast      (parallel)  "

seq_times  = [all_times[seq_label][i]  for i in plot_idx]
fast_times = [all_times[fast_label][i] for i in plot_idx]
speedups   = [all_times[seq_label][i] / all_times[fast_label][i] for i in plot_idx]

x         = np.arange(len(plot_dims))
bar_width  = 0.35

fig, ax1 = plt.subplots(figsize=(8, 5))
fig.suptitle("RDS Computation Speed: Original vs Fast", fontsize=13, fontweight="bold")

for bar_times, color, label, offset in [
    (seq_times,  "#d9534f", "Original (sequential)", -bar_width / 2),
    (fast_times, "#5cb85c", "Fast (parallel)",         bar_width / 2),
]:
    bars = ax1.bar(x + offset, bar_times, bar_width, label=label,
                   color=color, edgecolor="white")
    for bar in bars:
        h = bar.get_height()
        label_text = f"{h:.3f}s" if h < 0.1 else f"{h:.2f}s"
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 h + max(seq_times) * 0.01,
                 label_text,
                 ha="center", va="bottom", fontsize=8)

ax1.set_xticks(x)
ax1.set_xticklabels([f"D={d}" for d in plot_dims])
ax1.set_ylabel("Wall time (seconds)")
ax1.set_title("Absolute runtime")
ax1.legend()
ax1.set_ylim(bottom=0, top=max(seq_times) * 1.2)

plt.tight_layout()
plt.savefig("benchmark_speed.png", dpi=150)
plt.show()
print("\nPlot saved to benchmark_speed.png")
