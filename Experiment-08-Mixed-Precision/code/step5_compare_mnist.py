
# step5_compare_mnist.py
# Experiment 7 - Compare FP32 and AMP results on MNIST

import csv
import matplotlib.pyplot as plt

CSV_FILE = "results_mnist.csv"

# Read saved experiment results
with open(CSV_FILE, "r", newline="") as f:
    rows = list(csv.DictReader(f))

# Keep the latest result for each mode and batch size.
# This avoids counting the earlier baseline batch-128 run twice.
latest = {}

for row in rows:
    key = (row["mode"], row["batch_size"])
    latest[key] = row

results = list(latest.values())

# Convert successful measurements to numbers
valid = []

for row in results:
    if row["avg_epoch_s"] == "OOM":
        continue

    row["batch_size"] = int(row["batch_size"])
    row["avg_epoch_s"] = float(row["avg_epoch_s"])
    row["final_acc"] = float(row["final_acc"])
    row["peak_mem_mb"] = float(row["peak_mem_mb"])

    valid.append(row)

print("\nFP32 vs AMP - MNIST Comparison")
print("-" * 85)

print(
    f"{'Mode':<8} {'Batch':<8} {'Avg Time(s)':<14} "
    f"{'Accuracy(%)':<14} {'Memory(MB)':<12}"
)

for row in sorted(valid, key=lambda x: (x["mode"], x["batch_size"])):
    print(
        f"{row['mode']:<8} "
        f"{row['batch_size']:<8} "
        f"{row['avg_epoch_s']:<14.2f} "
        f"{row['final_acc']:<14.2f} "
        f"{row['peak_mem_mb']:<12.0f}"
    )

# Compare FP32 and AMP at batch size 128
fp32_128 = next(
    (r for r in valid
     if r["mode"] == "FP32" and r["batch_size"] == 128),
    None
)

amp_128 = next(
    (r for r in valid
     if r["mode"] == "AMP" and r["batch_size"] == 128),
    None
)

if fp32_128 and amp_128:
    speedup = fp32_128["avg_epoch_s"] / amp_128["avg_epoch_s"]

    memory_saving = (
        (fp32_128["peak_mem_mb"] - amp_128["peak_mem_mb"])
        / fp32_128["peak_mem_mb"]
    ) * 100

    accuracy_difference = (
        amp_128["final_acc"] - fp32_128["final_acc"]
    )

    print("\nBatch size 128 comparison:")
    print(f"AMP speedup: {speedup:.2f}x")
    print(f"Memory reduction: {memory_saving:.2f}%")
    print(f"Accuracy difference: {accuracy_difference:+.2f} percentage points")

# Largest successful batch size for each mode
for mode in ["FP32", "AMP"]:
    successful = [
        r["batch_size"] for r in valid if r["mode"] == mode
    ]

    if successful:
        print(f"Largest successful {mode} batch size: {max(successful)}")

# Create comparison graph
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for mode in ["FP32", "AMP"]:
    mode_rows = sorted(
        [r for r in valid if r["mode"] == mode],
        key=lambda x: x["batch_size"]
    )

    batches = [r["batch_size"] for r in mode_rows]
    times = [r["avg_epoch_s"] for r in mode_rows]
    memories = [r["peak_mem_mb"] for r in mode_rows]

    axes[0].plot(batches, times, marker="o", label=mode)
    axes[1].plot(batches, memories, marker="o", label=mode)

axes[0].set_title("Average Epoch Time")
axes[0].set_xlabel("Batch Size")
axes[0].set_ylabel("Time (seconds)")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Peak GPU Memory")
axes[1].set_xlabel("Batch Size")
axes[1].set_ylabel("Memory (MB)")
axes[1].legend()
axes[1].grid(True)

plt.suptitle("FP32 vs AMP - MNIST")
plt.tight_layout()
plt.savefig("comparison_mnist.png", dpi=300)
plt.show()

print("\nComparison graph saved as comparison_mnist.png")
