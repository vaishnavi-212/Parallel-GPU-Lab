
# step2_fp32_mnist.py
# Experiment 7 - FP32 Baseline Training using MNIST

from lab_common_mnist import run_experiment, save_result

print("\nStarting FP32 training on MNIST...")
print("Batch size: 128")
print("Epochs: 5")
print("AMP: Disabled\n")

result = run_experiment(
    use_amp=False,
    batch_size=128
)

save_result(result)

print("\nFP32 Training Result:")
for key, value in result.items():
    print(f"{key}: {value}")

print("\nResult saved to results_mnist.csv")
