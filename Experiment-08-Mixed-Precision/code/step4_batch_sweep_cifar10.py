from lab_common import run_experiment, save_result

batch_sizes = [32, 64, 128, 256]

print("\nCIFAR-10 Batch Size Sweep")
print("Testing FP32 and AMP\n")

for use_amp in [False, True]:

    mode = "AMP" if use_amp else "FP32"
    print(f"\n========== {mode} ==========")

    for batch_size in batch_sizes:

        print(f"\nTesting {mode}, batch size {batch_size}")

        try:
            result = run_experiment(
                use_amp=use_amp,
                batch_size=batch_size
            )

            save_result(result)

            print("Result:")
            for key, value in result.items():
                print(f"{key}: {value}")

        except RuntimeError as error:
            if "out of memory" in str(error).lower():
                print(f"OUT OF MEMORY at batch size {batch_size} ({mode})")
            else:
                raise

print("\nCIFAR-10 batch size sweep completed.")