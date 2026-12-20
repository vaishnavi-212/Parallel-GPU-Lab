# Experiment 08 — Mixed Precision Model Training

[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Mixed precision exploits lower-precision GPU operations and reduced tensor storage during training while retaining necessary FP32 operations and gradient scaling for numerical stability.

## Aim and problem statement

Train convolutional classification models on MNIST and CIFAR-10 using FP32 and PyTorch automatic mixed precision (AMP). Compare five-epoch training time, final test accuracy, and incremental peak allocated GPU memory at batch sizes 32, 64, 128 and 256.

## Theory and algorithm

- **FP32:** training operations use standard single-precision arithmetic.
- **AMP:** autocast selects suitable lower-precision CUDA operations while retaining FP32 for sensitive operations. Gradient scaling helps prevent FP16 gradient underflow.
- Normalize training and test data with training-set statistics, transfer tensors to the GPU, instantiate the CNN, train using batches, and evaluate test accuracy.
- Compare the same dataset, batch size, and epoch count. The scripts use GPU-resident datasets, so incremental peak allocation is additional allocated memory over the measured baseline, not the total VRAM occupancy.

```mermaid
flowchart LR
    A[MNIST or CIFAR-10] --> B[Normalize and load GPU tensors]
    B --> C[FP32 training]
    B --> D[AMP training]
    C --> E[Time, accuracy, memory]
    D --> E
    E --> F[Batch size comparison]
```

## Environment and dependencies

The supplied screenshots report RTX 5060 Ti, Python 3.12.10 and PyTorch 2.11.0+cu128. Requires compatible NVIDIA driver, CUDA-enabled PyTorch, torchvision, pandas (CIFAR-10 comparison), and matplotlib. Dataset downloads occur on initial training.

## Execution

All 12 Python scripts are included in `code/`. Two helper configuration errors found during final review were corrected: MNIST now loads MNIST and writes results_mnist.csv; CIFAR-10 writes results_cifar10.csv. The original recordings are unchanged; the corrected helpers have not been retrained or GPU-tested. They retain the original experiment numbering in comments. Run from a **separate working directory** so new CSVs, charts and downloaded datasets cannot overwrite the submitted evidence. In Windows PowerShell, starting in the Experiment 08 folder:

```powershell
$src = (Resolve-Path .\code).Path
$work = Join-Path $env:TEMP 'parallel-lab-exp08'
New-Item -ItemType Directory -Force -Path $work | Out-Null
Set-Location $work
py -3.12 "$src\step0_check.py"
py -3.12 "$src\step2_fp32_mnist.py"
py -3.12 "$src\step3_see_autocast_mnist.py"
py -3.12 "$src\step3_amp_mnist.py"
py -3.12 "$src\step4_batch_sweep_mnist.py"
py -3.12 "$src\step5_compare_mnist.py"
py -3.12 "$src\step2_fp32_cifar10.py"
py -3.12 "$src\step3_amp_cifar10.py"
py -3.12 "$src\step4_batch_sweep_cifar10.py"
py -3.12 "$src\step5_compare_cifar10.py"
```

The shared modules `lab_common.py` and `lab_common_mnist.py` implement preparation, CNN training, test accuracy, timing and CSV recording. Average epoch time excludes epoch 1 (warm-up) and evaluation, while total time sums the five training epochs. Memory is incremental peak allocated MiB (the program labels the field MB). The comparison scripts select the latest recorded result per mode and batch size.

## Recorded results at batch 128
| Dataset | Mode | Average epoch (s) | Accuracy (%) | Peak incremental memory (MB) |
|---|---|---:|---:|---:|
| CIFAR-10 | FP32 | 5.82 | 65.01 | 1016 |
| CIFAR-10 | AMP | 3.52 | 64.40 | 769 |
| MNIST | FP32 | 15.43 | 96.57 | 832 |
| MNIST | AMP | 11.69 | 96.72 | 449 |

Speedup = FP32 epoch time / AMP epoch time: 1.65x (CIFAR-10), 1.32x (MNIST).
Incremental allocated memory reduction = (FP32 - AMP) / FP32 x 100: 24.3% and 46.0%, respectively.

## Full batch sweep

The supplied [CIFAR-10 CSV](results/results_cifar10.csv) and [MNIST CSV](results/results_mnist.csv) contain all eight successful mode/batch combinations for each dataset plus the initial batch-128 runs. Latest rows are used for comparisons. At batch 128 the accuracy changes are −0.61 percentage points for CIFAR-10 and +0.15 for MNIST. Batch 256 is the largest tested successful batch, not the GPU limit.

![CIFAR-10 comparison](graphs/comparison_cifar10.png)

![MNIST comparison](graphs/comparison_mnist.png)

## Analysis and conclusion

AMP reduced the average epoch time and incremental peak allocation for both datasets at batch 128. Accuracy remained close in these runs, but separate training runs can vary and the result is not proof of accuracy equivalence. AMP was not faster for every batch size (CIFAR-10 batch 32 is a counterexample), showing that batch size, model shape, and fixed overhead matter. The partial CIFAR-10 FP32 sweep screenshot does not show its final batch-256 row; that result is recorded in the CSV. No new model training was run during this final packaging.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [lab_common.py](code/lab_common.py)
- [lab_common_mnist.py](code/lab_common_mnist.py)
- [step0_check.py](code/step0_check.py)
- [step2_fp32_cifar10.py](code/step2_fp32_cifar10.py)
- [step2_fp32_mnist.py](code/step2_fp32_mnist.py)
- [step3_amp_cifar10.py](code/step3_amp_cifar10.py)
- [step3_amp_mnist.py](code/step3_amp_mnist.py)
- [step3_see_autocast_mnist.py](code/step3_see_autocast_mnist.py)
- [step4_batch_sweep_cifar10.py](code/step4_batch_sweep_cifar10.py)
- [step4_batch_sweep_mnist.py](code/step4_batch_sweep_mnist.py)
- [step5_compare_cifar10.py](code/step5_compare_cifar10.py)
- [step5_compare_mnist.py](code/step5_compare_mnist.py)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 gpu and python environment**

![01 gpu and python environment](screenshots/01_gpu_and_python_environment.webp)

**02 pytorch cuda verification**

![02 pytorch cuda verification](screenshots/02_pytorch_cuda_verification.webp)

**03 mnist dataset download**

![03 mnist dataset download](screenshots/03_mnist_dataset_download.webp)

**04 mnist fp32 autocast and amp training**

![04 mnist fp32 autocast and amp training](screenshots/04_mnist_fp32_autocast_and_amp_training.webp)

**05 mnist batch sweep fp32**

![05 mnist batch sweep fp32](screenshots/05_mnist_batch_sweep_fp32.webp)

**06 mnist batch sweep amp**

![06 mnist batch sweep amp](screenshots/06_mnist_batch_sweep_amp.webp)

**07 mnist comparison summary**

![07 mnist comparison summary](screenshots/07_mnist_comparison_summary.webp)

**08 cifar10 fp32 training**

![08 cifar10 fp32 training](screenshots/08_cifar10_fp32_training.webp)

**09 cifar10 amp training**

![09 cifar10 amp training](screenshots/09_cifar10_amp_training.webp)

**10 cifar10 batch sweep fp32 partial**

![10 cifar10 batch sweep fp32 partial](screenshots/10_cifar10_batch_sweep_fp32_partial.webp)

**11 gpu monitor during cifar10 sweep**

![11 gpu monitor during cifar10 sweep](screenshots/11_gpu_monitor_during_cifar10_sweep.webp)

**12 cifar10 batch sweep amp part1**

![12 cifar10 batch sweep amp part1](screenshots/12_cifar10_batch_sweep_amp_part1.webp)

**13 cifar10 batch sweep amp part2**

![13 cifar10 batch sweep amp part2](screenshots/13_cifar10_batch_sweep_amp_part2.webp)


</details>

<details>
<summary>Performance visualizations</summary>

**comparison cifar10**

![comparison cifar10](graphs/comparison_cifar10.png)

**comparison mnist**

![comparison mnist](graphs/comparison_mnist.png)


</details>
