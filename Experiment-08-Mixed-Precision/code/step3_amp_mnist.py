
# step3_amp_mnist.py
# Experiment 7 - Automatic Mixed Precision Training on MNIST

from lab_common_mnist import run_experiment, save_result

print("\nStarting AMP training on MNIST...")
print("Batch size: 128")
print("Epochs: 5")
print("AMP: Enabled\n")

result = run_experiment(
    use_amp=True,
    batch_size=128
)

save_result(result)

print("\nAMP Training Result:")
for key, value in result.items():
    print(f"{key}: {value}")

print("\nResult saved to results_mnist.csv")
