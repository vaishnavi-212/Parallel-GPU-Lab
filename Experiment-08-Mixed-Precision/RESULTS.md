# Experiment 08 — Mixed Precision Model Training

## Aim
Compare FP32 and automatic mixed precision (AMP) CNN training on CIFAR-10 and MNIST, measuring epoch time, test accuracy and incremental peak allocated GPU memory.

## Environment and artifacts
The original CSV measurements and PNG charts are preserved. Two source configuration errors were corrected in the helpers; no GPU rerun was performed. The original scripts use Experiment 7 numbering. The supplied screenshots show an NVIDIA GeForce RTX 5060 Ti, Python 3.12.10 and CUDA-enabled PyTorch 2.11.0+cu128.

## Recorded results
The following values use the latest recorded batch-128 row for each mode and dataset.

| Dataset | Mode | Average epoch (s) | Accuracy (%) | Peak incremental memory (MB) |
|---|---|---:|---:|---:|
| CIFAR-10 | FP32 | 5.82 | 65.01 | 1016 |
| CIFAR-10 | AMP | 3.52 | 64.40 | 769 |
| MNIST | FP32 | 15.43 | 96.57 | 832 |
| MNIST | AMP | 11.69 | 96.72 | 449 |

Speedup = FP32 epoch time / AMP epoch time: 1.65x (CIFAR-10), 1.32x (MNIST).
Incremental allocated memory reduction = (FP32 - AMP) / FP32 x 100: 24.3% and 46.0%, respectively.

## Existing comparison charts
![CIFAR-10 comparison](graphs/comparison_cifar10.png)
![MNIST comparison](graphs/comparison_mnist.png)

## Measurement interpretation
- The earlier runs used CUDA-enabled PyTorch; the environment is shown in the screenshots.
- The original CSVs are preserved in [results/](results/).
- Supplied execution screenshots are included below.
- Batch 256 is the largest recorded tested batch, not a proven hardware maximum.
- The CSVs contain repeated batch-128 runs; distinguish initial runs from sweep results.
- No new training was executed when packaging this archive.

## Conclusion
The supplied measurements show faster average epochs and lower incremental peak allocated memory with AMP at batch 128 on both datasets. Accuracy changes are dataset-dependent. Repeatability remains to be verified.
