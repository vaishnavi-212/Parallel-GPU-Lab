from lab_common import run_experiment, save_result

print("\nStarting AMP training on CIFAR-10...")
print("Batch size: 128")
print("Epochs: 5")
print("AMP: Enabled\n")

result = run_experiment(use_amp=True, batch_size=128)
save_result(result)

print("\nCIFAR-10 AMP Training Result:")
for key, value in result.items():
    print(f"{key}: {value}")