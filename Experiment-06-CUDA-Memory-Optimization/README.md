# Experiment 06 — CUDA Memory Optimization


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Demonstrates the direct impact of coalescing and shared-memory staging on effective bandwidth, while keeping correctness checks and kernel timing distinct.

## Aim

Study how CUDA global-memory access patterns affect performance by comparing an uncoalesced transpose with a shared-memory coalesced transpose, then measure a naive matrix multiplication kernel.

## Problem statement

Implement two GPU matrix-transpose kernels with identical input data: a direct version whose stores are strided across rows, and a tiled version that stages data in shared memory so global loads and stores are coalesced. Implement the manual's naive CUDA matrix multiplication as a second workload. Validate GPU results against CPU-side references and use CUDA events to time the GPU work.

## Objectives

- Explain warp-level memory coalescing and its effect on memory transactions.
- Use a padded shared-memory tile and a barrier to transpose data while coalescing both global reads and writes.
- Compare the two transpose kernels on the same matrix dimensions and contents.
- Validate each full transpose and validate matrix multiplication against CPU reference calculations.
- Measure kernel time, transfer time, effective transpose bandwidth, matrix-multiplication GFLOPS, and transpose speedup.

## Hardware and software

| Component | Configuration |
|---|---|
| CPU | Intel Core i5-13400, 16 logical processors |
| System memory | Approximately 32 GB |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM |
| Operating system | Windows |
| CUDA Toolkit | 13.5 |
| Host compiler | Visual Studio 2026 C++ Build Tools, x64 Developer Command Prompt |

Required tools are the NVIDIA driver, CUDA Toolkit with `nvcc`, and a Visual Studio C++ host compiler configured in the Developer Command Prompt. The implementation uses only CUDA runtime and C/C++ standard library facilities; no extra packages are required.

## Theory

### Memory coalescing

CUDA threads execute in warps (commonly 32 threads). When neighboring lanes access neighboring global-memory addresses, the memory system can serve the warp with fewer transactions. Strided or scattered addresses require more transactions and reduce useful bandwidth.

### Matrix transpose

For a row-major square matrix, element `(r,c)` is stored at `r*N+c`. Transpose produces:

\[
T_{c,r}=A_{r,c}.
\]

In the uncoalesced implementation, a thread reads a neighboring input element, but the corresponding output stores from neighboring lanes are separated by a stride of `N`. The optimized version loads a `32x32` tile coalescently, synchronizes, then stores it transposed with coalesced global accesses. Its shared tile is `[32][33]`; the extra column reduces shared-memory bank conflicts during the transposed read.

### Naive matrix multiplication

For square matrices:

\[
C_{r,c}=\sum_{k=0}^{N-1} A_{r,k}B_{k,c}.
\]

One CUDA thread computes each output element. The manual's naive kernel reloads operands from global memory inside the inner loop and does not reuse them through shared memory. This is the required matrix-multiplication baseline; the manual does not require a tiled matrix-multiplication optimization, so none is added.

### Performance formulas

With float32 data and kernel time in seconds:

\[
BW_{transpose}=\frac{2N^2\times4\ bytes}{T_{kernel}},\quad
GFLOPS_{matmul}=\frac{2N^3}{T_{kernel}\times10^9},\quad
Speedup=\frac{T_{uncoalesced}}{T_{coalesced}}.
\]

The program prints kernel time in milliseconds and computes the corresponding decimal GB/s and GFLOPS. H2D/D2H transfer bandwidth is bytes copied divided by measured transfer seconds. Transfer timing is reported separately from kernel timing.

## Implementation and algorithms

Source: [CUDA implementation](code/exp6_cuda_memory.cu)

The program has two parts:

1. **Transpose comparison:** create deterministic input values (`i % 1000`), copy the same input to the GPU, and run the uncoalesced and coalesced kernels. Each uses a `32x32` block, a ceiling-divided 2D grid, a warm-up launch, and 20 timed launches. Copy each output back and compare every element with the expected transpose. Report maximum absolute error and PASS/FAIL.
2. **Naive matrix multiplication:** initialize deterministic `N x N` float matrices, copy them to the GPU, and launch one thread per output element with `16x16` blocks and a ceiling-divided grid. Warm up and average five CUDA-event-timed launches. Copy output back and compare 20 deterministic spread samples against a double-precision CPU dot-product reference using the manual tolerance `1e-3*abs(reference)+1e-3`.

CUDA runtime calls and kernel launches are checked. Device buffers and pinned host buffers are released through RAII. The transpose handles dimensions not divisible by 32; matrix multiplication handles dimensions not divisible by 16. Default sizes follow the manual: transpose `4096x4096`, matrix multiplication `1024x1024`. Two optional command-line integers set those sizes.

## Compilation and execution — Windows CMD

Open **x64 Native Tools Command Prompt for Visual Studio 2026** (or the corresponding x64 Developer Command Prompt). This loads `cl.exe` for NVCC. The commands below assume the current directory is the workspace root.

```cmd
where cl
where nvcc
nvidia-smi
nvcc --version
```

Compile to a directory under the Windows temporary path, outside the repository:

```cmd
if not exist "%TEMP%\parallel-lab-exp06" mkdir "%TEMP%\parallel-lab-exp06"
nvcc -O2 -arch=native "Experiment-06-CUDA-Memory-Optimization\code\exp6_cuda_memory.cu" -o "%TEMP%\parallel-lab-exp06\exp6_cuda_memory.exe"
```

Run the manual's default workload:

```cmd
"%TEMP%\parallel-lab-exp06\exp6_cuda_memory.exe"
```

Optional dimensions (transpose size first, matrix-multiplication size second):

```cmd
"%TEMP%\parallel-lab-exp06\exp6_cuda_memory.exe" 2048 512
```

For repeated observations, execute the default command three times and record each actual run separately. The first GPU run may include startup variability. Do not combine or replace those outputs with reference values.


## Recorded observations


RTX 5060 Ti, CUDA 13.5.37, driver 621.24, compute capability 12.0. Windows Developer Command Prompt.

Three default runs (transpose 4096, matmul 1024), one smaller run and one edge-dimension run. All transpose checks passed with zero maximum error; matrix multiplication passed 20 CPU-reference samples per run (not exhaustive validation).

## Default averages

- Uncoalesced: 0.794950 ms, 168.838 GB/s.
- Coalesced: 0.420411 ms, 319.254 GB/s.
- Mean reported speedup: 1.891x; time reduction 47.11%.
- Naive matmul: 1.371236 ms, 1566.094 GFLOPS.

## Evidence and analysis

[Raw measured results](results/benchmarks.csv) include transfer timings. Effective transpose bandwidth is 2*N*N*4 bytes divided by kernel time. Shared-memory coalescing improves effective bandwidth; smaller matrices may benefit from caching, so effective bandwidth is not a direct measurement of DRAM bandwidth. Transfer times are separate from kernel times. Naive matmul is a baseline only.

![Transpose timing](graphs/transpose_time.png)

![Bandwidth](graphs/transpose_bandwidth.png)

![Matmul throughput](graphs/matmul_throughput.png)

## Conclusion

Coalesced transpose reduced kernel time in every measured run, preserving exact transpose correctness. Non-aligned sizes passed the reported checks. No optimized matmul comparison was performed.


The smaller 2048/512 and edge 2051/513 tests also passed the reported checks. The measured transpose speedups were 3.339× and 1.674× respectively. The scope is the two transpose implementations plus naive matmul; no optimized matrix-multiply result is claimed.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [exp6_cuda_memory.cu](code/exp6_cuda_memory.cu)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 gpu configuration**

![01 gpu configuration](screenshots/01-gpu-configuration.png)

**02 cuda compiler configuration**

![02 cuda compiler configuration](screenshots/02-cuda-compiler-configuration.png)

**03 cuda compilation success**

![03 cuda compilation success](screenshots/03-cuda-compilation-success.png)

**04 transpose kernel results**

![04 transpose kernel results](screenshots/04-transpose-kernel-results.png)

**05 matmul results**

![05 matmul results](screenshots/05-matmul-results.png)

**06 default run 1**

![06 default run 1](screenshots/06-default-run-1.png)

**07 default run 2**

![07 default run 2](screenshots/07-default-run-2.png)

**08 default run 3**

![08 default run 3](screenshots/08-default-run-3.png)

**09 smaller matrix benchmark**

![09 smaller matrix benchmark](screenshots/09-smaller-matrix-benchmark.png)

**10 edge dimension validation**

![10 edge dimension validation](screenshots/10-edge-dimension-validation.png)


</details>

<details>
<summary>Performance visualizations</summary>

**matmul throughput**

![matmul throughput](graphs/matmul_throughput.png)

**transpose bandwidth**

![transpose bandwidth](graphs/transpose_bandwidth.png)

**transpose time**

![transpose time](graphs/transpose_time.png)


</details>
