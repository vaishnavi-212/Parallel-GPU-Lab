
# step4_batch_sweep_mnist.py
# Experiment 7 - Batch Size Sweep using MNIST

import gc
import torch

from lab_common_mnist import run_experiment, save_result

BATCH_SIZES = [32, 64, 128, 256]

print("\nMNIST Batch Size Sweep")
print("Batch sizes:", BATCH_SIZES)
print("Epochs: 5")
print("Modes: FP32 and AMP")

for use_amp in [False, True]:

    mode = "AMP" if use_amp else "FP32"

    print(f"\n========== {mode} ==========")

    for batch_size in BATCH_SIZES:

        print(f"\nTesting {mode}, batch size {batch_size}")

        try:
            result = run_experiment(
                use_amp=use_amp,
                batch_size=batch_size
            )

            save_result(result)

            print("Result:", result)

        except torch.cuda.OutOfMemoryError:

            print(f"OUT OF MEMORY: {mode}, batch size {batch_size}")

            oom_result = {
                "mode": mode,
                "batch_size": batch_size,
                "epochs": 5,
                "avg_epoch_s": "OOM",
                "total_s": "OOM",
                "final_acc": "OOM",
                "peak_mem_mb": "OOM"
            }

            save_result(oom_result)

            gc.collect()
            torch.cuda.empty_cache()

print("\nBatch size sweep completed.")
print("Results saved in results_mnist.csv")

