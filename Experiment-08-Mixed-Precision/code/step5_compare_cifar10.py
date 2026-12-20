import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results_cifar10.csv")

# Keep the latest result for each mode and batch size
df = df.drop_duplicates(
    subset=["mode", "batch_size"],
    keep="last"
)

print("\nCIFAR-10 FP32 vs AMP Comparison\n")

print(
    df[[
        "mode",
        "batch_size",
        "avg_epoch_s",
        "total_s",
        "final_acc",
        "peak_mem_mb"
    ]].to_string(index=False)
)

# Create comparison graphs
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for mode in ["FP32", "AMP"]:
    subset = df[df["mode"] == mode].sort_values("batch_size")

    axes[0].plot(
        subset["batch_size"],
        subset["avg_epoch_s"],
        marker="o",
        label=mode
    )

    axes[1].plot(
        subset["batch_size"],
        subset["peak_mem_mb"],
        marker="o",
        label=mode
    )

axes[0].set_title("CIFAR-10 Average Epoch Time")
axes[0].set_xlabel("Batch Size")
axes[0].set_ylabel("Time (seconds)")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("CIFAR-10 Peak GPU Memory")
axes[1].set_xlabel("Batch Size")
axes[1].set_ylabel("Memory (MB)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig("comparison_cifar10.png", dpi=300)
plt.show()

print("\nSaved comparison_cifar10.png")
