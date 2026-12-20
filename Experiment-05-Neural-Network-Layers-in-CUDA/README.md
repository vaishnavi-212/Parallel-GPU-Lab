# Experiment 05 — Neural Network Layers in CUDA


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Maps the dense operations and nonlinear activations used in neural-network inference to CUDA kernels and validates the GPU against a CPU reference.

## Aim

Implement a small neural network forward pass on the CPU and GPU, validate the CUDA result against the CPU reference, and measure computation and data-transfer costs.

## Official problem statement

Implement and evaluate custom CUDA kernels for matrix multiplication with bias, ReLU activation, and sigmoid activation. Run the same forward pass on CPU and GPU, validate the outputs, measure execution time, and calculate speedup. The reference manual's network has two fully connected layers and performs inference only; it does not train the network.

## Objectives

- Implement a CPU reference and CUDA kernels for dense matrix multiplication with bias, ReLU, and sigmoid.
- Handle output dimensions that are not multiples of the CUDA tile size.
- Check small known-answer kernel cases and compare the full CPU and GPU outputs.
- Measure CPU forward-pass time, GPU kernel-only time, and GPU end-to-end time, with host/device transfer times reported separately.

## Hardware and software

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13400, 16 logical processors |
| Memory | Approximately 32 GB RAM |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM |
| OS | Windows; Ubuntu WSL2 also available |
| CUDA | CUDA Toolkit 13.5; native Windows CUDA path preferred |
| Host compiler | Visual Studio C++ compiler (use a Visual Studio Developer PowerShell) |

The program needs a working NVIDIA driver, CUDA Toolkit/NVCC, and a compatible Visual Studio C++ host compiler. No external dataset or third-party library is used.

## Theory

For a batch of input rows, the network computes:

\[
Z_1 = XW_1 + b_1, \qquad A_1 = \operatorname{ReLU}(Z_1)=\max(0,Z_1)
\]
\[
Z_2 = A_1W_2 + b_2, \qquad Y = \sigma(Z_2)=\frac{1}{1+e^{-Z_2}}
\]

Bias is broadcast across each row. The sigmoid implementation uses a sign-dependent expression to avoid unnecessary overflow for large-magnitude inputs. The network dimensions are batch 256, input 128, hidden 64, and output 10. Thus `X` is `256x128`, `W1` is `128x64`, `W2` is `64x10`, and `Y` is `256x10`.

The manual requires dense layers, bias addition, ReLU, sigmoid, and a CPU/GPU forward-pass comparison. Softmax, convolution, and pooling are outside this experiment's stated requirements and are not added.

## Algorithms and CUDA mapping

The CPU reference and GPU use the same deterministic single-precision inputs and weights. Input values are initialized using the manual's sine/cosine formulas. The CPU evaluates each output element with a serial inner-product loop, adds bias, then applies the activation.

Each CUDA matrix output element is assigned to one thread in a two-dimensional grid. Matrix kernels use `16x16` blocks and bounds checks for partial edge tiles. Each activation output is assigned to one thread in a one-dimensional grid of 256 threads per block, also with a bounds check. The sequence is dense+bias, ReLU, dense+bias, sigmoid. Device allocations are released by RAII wrappers; CUDA calls and kernel launches are checked.

Before the main forward pass, small known-answer tests check matrix multiplication with bias (`23, 27, 50, 63`), ReLU, and sigmoid. Full output correctness uses maximum absolute error and a tolerance of `1e-4`.

## Source code

- [CUDA and CPU implementation](code/neural_network.cu)

## Compilation and execution — Windows CMD

Open the x64 Native Tools Command Prompt for Visual Studio and enter this experiment folder from the lab root. The host compiler must be in PATH.

```cmd
cd Experiment-05-Neural-Network-Layers-in-CUDA
where cl.exe
where nvcc
nvidia-smi
nvcc --version
set "BIN_DIR=%TEMP%\parallel-lab-exp05"
if not exist "%BIN_DIR%" mkdir "%BIN_DIR%"
nvcc -O2 -arch=native code\neural_network.cu -o "%BIN_DIR%\neural_network.exe"
"%BIN_DIR%\neural_network.exe"
```

Run the compile command only after the developer environment is loaded and execute only if compilation succeeds. Timing covers CPU forward pass, CUDA-event kernel-only time and the host-measured end-to-end phase (input copies, kernels, synchronization, output copy); allocations/warm-up are outside the repeated timings.

## Environment
NVIDIA GeForce RTX 5060 Ti; driver 621.24; CUDA Toolkit 13.5.37; Visual Studio 2026 x64 compiler environment. Native Windows execution.

## Workload and validation
Two dense layers with bias, ReLU and stable sigmoid. Batch 256, input 128, hidden 64, output 10. Matrix block 16×16; layer 1 grid 4×16; layer 2 grid 1×16; activation block 256 threads. Matrix+bias known answer (23, 27, 50, 63), ReLU, sigmoid and full forward pass all PASS. Maximum absolute error displayed 0.000000 (tolerance < 0.000100); displayed precision does not establish exact equality.

## Measured average times
| Metric | ms |
|---|---:|
| CPU forward | 0.992305 |
| GPU kernels | 0.027797 |
| Host to device | 0.072805 |
| Device to host | 0.042235 |
| GPU end-to-end | 0.146370 |

Reported CPU/kernel speedup: 35.698535×. Reported CPU/end-to-end speedup: 6.779429×. Speedup = CPU time / GPU time. End-to-end time reduction approximately 85.25%. Transfer times total 0.115040 ms; separately reported components need not sum exactly to end-to-end timing. Transfer overhead substantially reduces the kernel-only advantage.

## Evidence
- [01-cuda-environment.png](screenshots/01-cuda-environment.png)
- [02-compilation-success.png](screenshots/02-compilation-success.png)
- [03-kernel-validation.png](screenshots/03-kernel-validation.png)
- [04-forward-pass-results.png](screenshots/04-forward-pass-results.png)
- [05-performance-breakdown.png](screenshots/05-performance-breakdown.png)

The five images are crops of two actual terminal captures; forward-pass and timing evidence overlap intentionally. The environment crop omits the mistyped compiler lookup; the compilation crop shows the corrected x64 compiler lookup and generated executable. No new runs or fabricated outputs were added. Timing averages are as printed; individual samples and repetition count are not visible, so variability cannot be assessed.

## Graphs and data
- [CPU/GPU comparison](graphs/cpu_gpu_comparison.png)
- [GPU timing breakdown](graphs/gpu_timing_breakdown.png)
- [Timings CSV](results/timings.csv)
- [Validation CSV](results/validation.csv)

## Conclusion
The CUDA implementation successfully executed the two-layer forward pass on the RTX 5060 Ti and matched the CPU reference within the stated tolerance. GPU acceleration improved both kernel-only and end-to-end time for this workload. These results demonstrate inference operations, not model training, and do not establish speedups for other network sizes.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [neural_network.cu](code/neural_network.cu)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 cuda environment**

![01 cuda environment](screenshots/01-cuda-environment.png)

**02 compilation success**

![02 compilation success](screenshots/02-compilation-success.png)

**03 kernel validation**

![03 kernel validation](screenshots/03-kernel-validation.png)

**04 forward pass results**

![04 forward pass results](screenshots/04-forward-pass-results.png)

**05 performance breakdown**

![05 performance breakdown](screenshots/05-performance-breakdown.png)


</details>

<details>
<summary>Performance visualizations</summary>

**cpu gpu comparison**

![cpu gpu comparison](graphs/cpu_gpu_comparison.png)

**gpu timing breakdown**

![gpu timing breakdown](graphs/gpu_timing_breakdown.png)


</details>
