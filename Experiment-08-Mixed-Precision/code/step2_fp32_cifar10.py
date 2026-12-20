
# step2_fp32_cifar10.py
# Experiment 7 - FP32 Baseline Training using CIFAR-10

from lab_common import run_experiment, save_result

print("\nStarting FP32 training on CIFAR-10...")
print("Batch size: 128")
print("Epochs: 5")
print("AMP: Disabled\n")

result = run_experiment(
    use_amp=False,
    batch_size=128
)

save_result(result)

print("\nCIFAR-10 FP32 Training Result:")
for key, value in result.items():
    print(f"{key}: {value}")

print("\nResult saved to results_cifar10.csv")
