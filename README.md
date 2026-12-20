# Parallel and GPU Computing Lab

**Vaishnavi K · Semester 5 · Experiments 01–08**

A collection of eight practical experiments covering CPU parallel programming, synchronization and memory systems, CUDA programming, performance profiling, and mixed-precision deep learning. Each experiment includes source code, reproducible instructions, actual execution evidence, measurements, analysis, and a conclusion.

## Learning journey

```mermaid
flowchart TD
    A["01 | Parallel execution models"] --> B["02 | Thread management"]
    B --> C["03 | Synchronization"]
    C --> D["04 | Cache coherence and NUMA"]
    D --> E["05 | CUDA neural network layers"]
    E --> F["06 | CUDA memory optimization"]
    F --> G["07 | Profiling and GPU utilization"]
    G --> H["08 | Mixed precision training"]
```

The first four experiments develop the CPU foundations: decomposing computation, coordinating threads, protecting shared state, and understanding memory behavior. The final four apply these concepts to GPU kernels, memory layout, stream-level overlap and neural-network training.

## Experiment index

| Experiment | Implementation | Significance | Key observed result |
|---|---|---|---|
| [01 · Matrix multiplication](Experiment-01-Matrix-Multiplication/README.md) | Sequential C, OpenMP, MPI, CUDA | Compare serial, shared-memory, distributed-memory and GPU execution models. | 4000² CUDA: 129.039 ms total phase; 16M outputs correct. CPU/MPI evidence is historical. |
| [02 · Multithreading](Experiment-02-Multithreading/README.md) | Pthreads, OpenMP, reductions | Understand thread creation, division of work, races and thread scaling. | 16 threads: Pthreads 7.18×, OpenMP 5.77× vs sequential mean. |
| [03 · Synchronization](Experiment-03-Synchronization/README.md) | Critical, atomic, locks, barriers, semaphore | Protect shared state and coordinate stages while measuring contention. | Atomic 0.213809 s at eight threads; all synchronized comparison counts correct. |
| [04 · Cache coherence and NUMA](Experiment-04-Cache-Coherence-and-NUMA/README.md) | MSI/MESI/MOESI, false sharing, first touch | Understand coherence, cache-line layout, and topology-aware memory access. | 4-thread combined padding improved time 2.34×; WSL exposed one NUMA node. |
| [05 · Neural network layers in CUDA](Experiment-05-Neural-Network-Layers-in-CUDA/README.md) | Dense+bias, ReLU, sigmoid | Map inference operators to GPU kernels and verify numerical output. | 6.78× end-to-end speedup; complete forward pass PASS. |
| [06 · CUDA memory optimization](Experiment-06-CUDA-Memory-Optimization/README.md) | Global memory, shared memory, transpose, matmul | Improve memory access patterns and measure effective bandwidth. | Coalesced transpose: 1.891× average reported speedup; 319.254 GB/s. |
| [07 · Profiling and GPU utilization](Experiment-07-Profiling-and-GPU-Utilization/README.md) | PyTorch profiler, streams, pinned memory, Nsight | Locate idle gaps, overlap transfers with compute, and inspect hardware counters. | 4.012631 → 1.866310 s; 2.15×; comparison PASS. |
| [08 · Mixed precision training](Experiment-08-Mixed-Precision/README.md) | FP32, AMP, CNN, MNIST, CIFAR-10 | Compare training time, accuracy, and incremental GPU memory across batch sizes. | Batch 128 AMP speedups: CIFAR-10 1.65×; MNIST 1.32×. |


## Selected performance observations

These are within-experiment comparisons, not a cross-workload ranking. Timing scopes and baseline definitions differ.

| Experiment | Baseline | Improved | Observed comparison |
|---|---:|---:|---:|
| 02 · Pthreads summation, 16 threads | 0.4544224 s | 0.063272 s | 7.18× |
| 03 · Critical vs atomic, 8 threads | 0.814849 s | 0.213809 s | 3.81× |
| 04 · Adjacent vs padded, 4 threads (combined default) | 0.013229 s | 0.005654 s | 2.34× |
| 05 · CPU vs GPU end-to-end | 0.992305 ms | 0.146370 ms | 6.78× |
| 06 · Uncoalesced vs coalesced transpose | 0.794950 ms | 0.420411 ms | 1.891× mean reported |
| 07 · Blocking vs double-buffered GPU workload | 4.012631 s | 1.866310 s | 2.15× |
| 08 · CIFAR-10 FP32 vs AMP at batch 128 | 5.82 s/epoch | 3.52 s/epoch | 1.65× |
| 08 · MNIST FP32 vs AMP at batch 128 | 15.43 s/epoch | 11.69 s/epoch | 1.32× |

Experiment 01's historical CPU and MPI timings are not directly comparable with the newer FP32 CUDA timings. The CUDA transfer-plus-kernel phase is shown separately in its README.

### GPU optimization examples

![Transpose effective bandwidth](Experiment-06-CUDA-Memory-Optimization/graphs/transpose_bandwidth.png)

![GPU workload end-to-end comparison](Experiment-07-Profiling-and-GPU-Utilization/graphs/01_end-to-end_time.png)

![MNIST mixed precision comparison](Experiment-08-Mixed-Precision/graphs/comparison_mnist.png)

## Hardware and software

| Component | Recorded configuration |
|---|---|
| CPU | Intel Core i5-13400 (10 physical cores, 16 logical processors on Windows) |
| RAM | Approximately 32 GB |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB class (16,311 MiB reported) |
| GPU driver / toolkit | NVIDIA driver 621.24; CUDA Toolkit 13.5.37 |
| CPU environment | Ubuntu WSL2; GCC 15.2.0; Pthreads and OpenMP; Open MPI 5.0.10 available on the college PC |
| CUDA environment | Windows x64 Visual Studio 2026 C++ Build Tools and NVCC |
| Python | Windows Python 3.12; WSL Python 3.14.4 |
| GPU Python and profiling | Experiment 07: PyTorch 2.14.1+cu132, Nsight Systems and Nsight Compute; Experiment 08: earlier PyTorch 2.11.0+cu128, torchvision and matplotlib |

The historical Experiment 01 CPU/MPI runs used separate lab environments. WSL exposed 16 logical CPUs and one NUMA node. The table reports recorded runtime environments rather than requirements for reading this repository.

## Repository structure

```text
Parallel-Computing-GPU/
├── README.md
├── VERIFICATION.md
├── .gitignore
├── Experiment-01-Matrix-Multiplication/
├── Experiment-02-Multithreading/
├── Experiment-03-Synchronization/
├── Experiment-04-Cache-Coherence-and-NUMA/
├── Experiment-05-Neural-Network-Layers-in-CUDA/
├── Experiment-06-CUDA-Memory-Optimization/
├── Experiment-07-Profiling-and-GPU-Utilization/
├── Experiment-08-Mixed-Precision/
└── (each experiment contains)
    ├── README.md       # aim, theory, algorithm, build and run instructions
    ├── RESULTS.md      # measured results and limitations
    ├── code/           # C, CUDA or Python programs
    ├── screenshots/    # ordered student execution captures
    ├── results/        # measurement CSVs
    └── graphs/         # measured-data visualizations
```

## How to reproduce

1. Open the chosen experiment from the index and read its problem statement and dependencies.
2. Experiments 01–04: use Ubuntu/WSL for GCC, OpenMP and MPI instructions; Experiment 01 CUDA part and Experiments 05–06 use the native Windows developer compiler environment.
3. Experiments 07–08: use a CUDA-enabled Python environment. Profiling requires the appropriate NVIDIA utilities and permissions. Experiment 08 downloads datasets on initial execution.
4. Start with correctness validation, then run the measured workloads. Keep generated binaries, datasets, traces and new measurement output outside the submitted source archive.

## Reading the metrics

- **Speedup:** baseline time / improved time, using the same workload and compatible measurement scopes.
- **Parallel efficiency:** speedup / thread or rank count × 100%.
- **Effective bandwidth:** useful bytes processed / kernel duration, not necessarily physical DRAM traffic.
- **GPU utilization, kernel busy/window, occupancy:** separate metrics. Sampled device activity, a trace-derived time fraction, and active-warp residency are not interchangeable.
- **Correctness:** exact counters and known-answer outputs, numerical CPU-reference error checks, or model accuracy, depending on the workload.

## Evidence and integrity

All submitted benchmark numbers and screenshots are from the student's recorded lab activity or calculations from those observations. Charts represent the recorded data; no simulated measurements are represented as hardware results. Experiment 04's MSI/MESI/MOESI counters are explicitly simulated. Missing source evidence is not reconstructed: remote NUMA comparison was unavailable, the full Experiment 07 raw trace/log files and GUI timeline screenshots were not supplied, and parts of a few original captures are incomplete. See each experiment's limitations and [final verification notes](VERIFICATION.md).

Course manuals and the supplied standard reference archive guided the experiment scopes. The final package contains source and evidence for Experiments 01–08 only; no project or evaluation folders unrelated to these eight experiments are included.
