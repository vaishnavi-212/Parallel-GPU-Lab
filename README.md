<div align="center">

# Parallel & GPU Computing

### From Multicore Programming to High-Performance GPU Computing

**Vaishnavi K | B.E. | Semester 5**

A practical exploration of parallel algorithms, distributed computation, GPU architectures, memory optimization and accelerated deep learning.

![C](https://img.shields.io/badge/C-00599C?style=flat-square&logo=c&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![OpenMP](https://img.shields.io/badge/OpenMP-Multithreading-blue?style=flat-square)
![MPI](https://img.shields.io/badge/MPI-Message_Passing-orange?style=flat-square)

---

| Experiments | Team Evaluations | Source Files | Execution Evidence | Performance Graphs |
|:---:|:---:|:---:|:---:|:---:|
| **08** | **02** | **53** | **108** | **32** |

[Course Overview](#course-overview) •
[Experiments](#laboratory-experiments) •
[Evaluations](#team-laboratory-evaluations) •
[Performance](#performance-analysis) •
[Learnings](#key-course-learnings)

</div>

---

## Course Overview

Modern computing systems achieve performance not merely by increasing processor speed, but by intelligently distributing computation across multiple processing units.

This repository documents my practical learning journey through **Parallel and GPU Computing**, beginning with traditional sequential execution and progressing toward multicore processing, distributed memory architectures, massively parallel GPU computation and accelerated neural network training.

The experiments focus on three fundamental questions:

- How can a computational problem be divided into independent parallel tasks?
- How can multiple processing units cooperate while maintaining correctness?
- How can hardware resources be utilized efficiently to improve performance?

Rather than treating parallelism only as a means of reducing execution time, this laboratory explores the relationship between **algorithm design, hardware architecture, synchronization, memory behavior and computational efficiency**.

---

## Learning Roadmap

```mermaid
flowchart TD
    A["Parallel Computing Foundations"]

    A --> B["CPU Parallelism"]
    A --> C["Distributed Computing"]
    A --> D["GPU Computing"]

    B --> B1["Pthreads"]
    B --> B2["OpenMP"]
    B --> B3["Synchronization"]

    C --> C1["MPI"]
    C --> C2["Data Distribution"]
    C --> C3["Process Communication"]

    B3 --> E["Cache Coherence & NUMA"]

    D --> D1["CUDA Kernels"]
    D --> D2["GPU Memory Hierarchy"]
    D --> D3["Streams & Profiling"]

    D1 --> F["Neural Network Layers"]
    D2 --> G["Memory Optimization"]
    D3 --> H["GPU Utilization"]

    F --> I["Mixed Precision Training"]
    G --> I
    H --> I
```

The course progressively develops the ability to move from **writing correct parallel programs** to **designing, profiling and optimizing efficient computational workloads**.

---

## Computational Paradigms Explored

| Computing Model | Execution Unit | Memory Model | Primary Learning |
|---|---|---|---|
| Sequential Computing | Single execution flow | Local address space | Algorithmic baseline |
| Pthreads | CPU threads | Shared memory | Explicit thread management |
| OpenMP | CPU threads | Shared memory | Directive-based parallelism |
| MPI | Independent processes | Separate address spaces | Distributed computation and communication |
| CUDA | GPU threads and warps | Device memory | Massively parallel computation |
| Mixed Precision | GPU computation units | GPU memory | Numerical efficiency and training acceleration |

```mermaid
flowchart LR
    A["Computational Problem"] --> B{"Execution Model"}

    B --> C["Sequential CPU"]
    B --> D["Multicore CPU"]
    B --> E["MPI Processes"]
    B --> F["GPU Accelerator"]

    C --> C1["Single execution flow"]
    D --> D1["Multiple threads"]
    E --> E1["Multiple communicating processes"]
    F --> F1["Thousands of logical GPU threads"]
```

---

# Laboratory Experiments

## Experiment 01 — Matrix Multiplication

**Sequential Computing · OpenMP · MPI · CUDA**

Matrix multiplication introduces the fundamental differences between sequential processing, shared-memory parallelism, message passing and GPU acceleration.

The same numerical operation is implemented across four computational models to understand how workload distribution changes with the underlying architecture.

### Concepts Explored

- Sequential matrix multiplication
- Loop-level parallelism using OpenMP
- Matrix partitioning using MPI
- CUDA grid and block organization
- CPU-to-GPU memory transfers
- Kernel execution and numerical verification

### Key Learning

Matrix multiplication contains independent output computations that can be distributed across multiple workers. However, the effectiveness of parallelization depends on communication costs, memory access patterns, hardware capability and numerical precision.

The CUDA implementation successfully validated all **16 million output elements** of a 4000 × 4000 matrix.

### Documentation

[Experiment README](Experiment-01-Matrix-Multiplication/README.md) |
[Source Code](Experiment-01-Matrix-Multiplication/code/) |
[Results and Analysis](Experiment-01-Matrix-Multiplication/RESULTS.md) |
[Screenshots](Experiment-01-Matrix-Multiplication/screenshots/)

---

## Experiment 02 — Multithreading

**POSIX Threads · OpenMP · Parallel Reductions**

This experiment explores concurrent execution within a shared-memory environment using Pthreads and OpenMP.

### Concepts Explored

- Thread creation and termination
- Thread joining
- Workload partitioning
- Thread-local computation
- Shared variables and race conditions
- Mutex synchronization
- OpenMP parallel regions and reductions
- Thread scalability

### Key Learning

Pthreads provides explicit control over thread management, while OpenMP simplifies parallel execution through compiler directives.

Increasing the number of threads can improve computational throughput, but the improvement is limited by thread-management overhead, synchronization, available CPU resources and workload size.

### Recorded Performance

| Implementation | Speedup with 16 Threads |
|---|---:|
| Pthreads | 7.18× |
| OpenMP | 5.77× |

### Documentation

[Experiment README](Experiment-02-Multithreading/README.md) |
[Source Code](Experiment-02-Multithreading/code/) |
[Results and Analysis](Experiment-02-Multithreading/RESULTS.md) |
[Screenshots](Experiment-02-Multithreading/screenshots/)

---

## Experiment 03 — Synchronization Mechanisms

**Race Conditions · Critical Sections · Atomic Operations · Locks · Barriers · Semaphores**

Parallel execution introduces challenges when multiple threads access and modify shared resources.

This experiment investigates mechanisms that maintain correctness and coordinate execution between concurrent threads.

### Concepts Explored

- Race conditions
- Mutual exclusion
- OpenMP critical sections
- Atomic updates
- Lock-based synchronization
- Barrier synchronization
- POSIX semaphores
- Synchronization overhead

```mermaid
flowchart LR
    A["Multiple Threads"] --> B["Shared Resource"]
    B --> C{"Synchronization"}

    C -->|Absent| D["Race Condition"]
    C -->|Present| E["Protected Access"]

    D --> F["Incorrect / Unpredictable Result"]
    E --> G["Correct Result"]
```

### Key Learning

An unsynchronized program may appear faster because it performs incorrect work. Correctness must therefore be established before evaluating performance.

Atomic operations were more efficient than critical sections and locks for the tested shared-counter workload.

### Documentation

[Experiment README](Experiment-03-Synchronization/README.md) |
[Source Code](Experiment-03-Synchronization/code/) |
[Results and Analysis](Experiment-03-Synchronization/RESULTS.md) |
[Screenshots](Experiment-03-Synchronization/screenshots/)

---

## Experiment 04 — Cache Coherence and NUMA

**MSI · MESI · MOESI · False Sharing · Memory Locality**

Modern multicore systems maintain private caches while accessing shared main memory. This creates challenges related to cache consistency and memory placement.

### Concepts Explored

- Cache memory organization
- Cache coherence protocols
- MSI, MESI and MOESI states
- Cache-line invalidation
- False sharing
- Data padding
- First-touch memory access
- NUMA topology and CPU affinity

### Key Learning

Threads modifying independent variables can still interfere with each other when those variables occupy the same cache line.

Memory-aware data organization, such as padding, can reduce unnecessary cache coherence traffic and improve performance.

The available WSL environment exposed a single NUMA node; therefore, remote-node memory performance was not measured. Coherence protocol results were obtained using simulation.

### Documentation

[Experiment README](Experiment-04-Cache-Coherence-and-NUMA/README.md) |
[Source Code](Experiment-04-Cache-Coherence-and-NUMA/code/) |
[Results and Analysis](Experiment-04-Cache-Coherence-and-NUMA/RESULTS.md) |
[Screenshots](Experiment-04-Cache-Coherence-and-NUMA/screenshots/)

---

## Experiment 05 — Neural Network Layers in CUDA

**Dense Layers · Matrix Multiplication · ReLU · Sigmoid**

This experiment connects parallel computing with the mathematical operations underlying neural networks.

A two-layer neural network forward pass is implemented using custom CUDA kernels and compared with a CPU reference.

```mermaid
flowchart LR
    A["Input Tensor"] --> B["Dense Layer 1"]
    B --> C["ReLU Activation"]
    C --> D["Dense Layer 2"]
    D --> E["Sigmoid Activation"]
    E --> F["Output Tensor"]
```

### Concepts Explored

- Matrix multiplication with bias
- GPU implementation of activation functions
- Kernel launch configuration
- Parallel neural network inference
- CUDA event timing
- Host-to-device and device-to-host transfers
- CPU reference validation

### Key Learning

The mathematical operations used in neural networks naturally expose data parallelism.

GPU acceleration substantially reduces computation time for suitable workloads, but memory-transfer costs must be considered when evaluating complete application performance.

The recorded forward pass achieved **6.78× end-to-end speedup** while passing numerical validation.

### Documentation

[Experiment README](Experiment-05-Neural-Network-Layers-in-CUDA/README.md) |
[Source Code](Experiment-05-Neural-Network-Layers-in-CUDA/code/) |
[Results and Analysis](Experiment-05-Neural-Network-Layers-in-CUDA/RESULTS.md) |
[Screenshots](Experiment-05-Neural-Network-Layers-in-CUDA/screenshots/)

---

## Experiment 06 — CUDA Memory Optimization

**Global Memory · Shared Memory · Coalesced Access · Memory Bandwidth**

GPU performance depends not only on computational capability but also on the efficiency of memory transactions.

This experiment compares uncoalesced and coalesced matrix-transpose implementations and benchmarks naive matrix multiplication.

### Concepts Explored

- GPU memory hierarchy
- Global memory access
- Shared-memory tiling
- Memory coalescing
- Thread-block organization
- Effective memory bandwidth
- Floating-point throughput
- Memory-bound computation

```mermaid
flowchart TD
    A["CPU Host Memory"] -->|Host to Device| B["GPU Global Memory"]
    B --> C["Shared Memory"]
    C --> D["Registers"]
    D --> E["GPU Threads"]
    E -->|Output| B
    B -->|Device to Host| A
```

### Key Learning

Optimizing memory access patterns can significantly improve GPU performance without changing the mathematical operation.

The coalesced transpose implementation increased measured effective bandwidth from **168.838 GB/s to 319.254 GB/s**.

<div align="center">

![CUDA Memory Bandwidth](Experiment-06-CUDA-Memory-Optimization/graphs/transpose_bandwidth.png)

*Measured comparison of effective memory bandwidth.*

</div>

### Documentation

[Experiment README](Experiment-06-CUDA-Memory-Optimization/README.md) |
[Source Code](Experiment-06-CUDA-Memory-Optimization/code/) |
[Results and Analysis](Experiment-06-CUDA-Memory-Optimization/RESULTS.md) |
[Screenshots](Experiment-06-CUDA-Memory-Optimization/screenshots/)

---

## Experiment 07 — Profiling and GPU Utilization

**CUDA Streams · Pinned Memory · Double Buffering · NVIDIA Nsight**

Efficient GPU applications require more than fast individual kernels. Data transfers, synchronization and idle periods can prevent the GPU from being fully utilized.

### Concepts Explored

- GPU workload profiling
- NVIDIA-SMI monitoring
- PyTorch Profiler
- Nsight Systems
- Nsight Compute
- Pageable and pinned host memory
- Asynchronous memory transfers
- CUDA streams
- Double buffering
- GPU occupancy and resource utilization

```mermaid
flowchart TD
    A["Baseline Workload"] --> B["Collect Performance Measurements"]
    B --> C["Identify Idle Periods and Bottlenecks"]
    C --> D["Apply Pinned Memory and CUDA Streams"]
    D --> E["Overlap Data Transfer and Computation"]
    E --> F["Validate Numerical Correctness"]
    F --> G["Compare Optimized Performance"]
```

### Recorded Performance

| Metric | Baseline | Optimized |
|---|---:|---:|
| End-to-End Time | 4.012631 s | 1.866310 s |
| Throughput | 49.84 batches/s | 107.16 batches/s |
| Kernel Busy/Window | 43.45% | 87.48% |
| Copy/Kernel Overlap | 0 ms | 40.078 ms |

### Key Learning

Profiling provides insight into where execution time is actually spent. By overlapping communication and computation, idle periods can be reduced without changing the underlying numerical workload.

The optimized implementation achieved **2.15× end-to-end speedup** while preserving numerical correctness.

<div align="center">

![GPU Execution Time](Experiment-07-Profiling-and-GPU-Utilization/graphs/01_end-to-end_time.png)

</div>

### Documentation

[Experiment README](Experiment-07-Profiling-and-GPU-Utilization/README.md) |
[Source Code](Experiment-07-Profiling-and-GPU-Utilization/code/) |
[Results and Analysis](Experiment-07-Profiling-and-GPU-Utilization/RESULTS.md) |
[Screenshots](Experiment-07-Profiling-and-GPU-Utilization/screenshots/)

---

## Experiment 08 — Mixed Precision Training

**FP32 · Automatic Mixed Precision · CNN · MNIST · CIFAR-10**

This experiment investigates how numerical precision influences the computational efficiency of deep learning workloads.

Convolutional neural networks are trained using full precision and automatic mixed precision, comparing execution time, accuracy and GPU memory requirements.

### Concepts Explored

- FP32 and lower-precision floating-point representations
- Automatic mixed precision
- Automatic casting
- Gradient scaling
- GPU memory consumption
- CNN training
- Batch-size effects
- Performance–accuracy trade-offs

### Recorded Performance — Batch Size 128

| Dataset | FP32 Epoch Time | AMP Epoch Time | Speedup |
|---|---:|---:|---:|
| CIFAR-10 | 5.82 s | 3.52 s | 1.65× |
| MNIST | 15.43 s | 11.69 s | 1.32× |

### Recorded Memory Comparison

| Dataset | FP32 | AMP | Reduction |
|---|---:|---:|---:|
| CIFAR-10 | 1016 MB | 769 MB | 24.3% |
| MNIST | 832 MB | 449 MB | 46.0% |

These memory figures represent recorded incremental peak allocated GPU memory.

### Key Learning

Mixed precision can improve training speed and reduce GPU memory requirements by using lower precision for suitable operations while preserving higher precision where numerical stability is important.

Performance improvements must be evaluated alongside classification accuracy.

| CIFAR-10 | MNIST |
|:---:|:---:|
| ![CIFAR-10 Comparison](Experiment-08-Mixed-Precision/graphs/comparison_cifar10.png) | ![MNIST Comparison](Experiment-08-Mixed-Precision/graphs/comparison_mnist.png) |

### Documentation

[Experiment README](Experiment-08-Mixed-Precision/README.md) |
[Source Code](Experiment-08-Mixed-Precision/code/) |
[Results and Analysis](Experiment-08-Mixed-Precision/RESULTS.md) |
[Screenshots](Experiment-08-Mixed-Precision/screenshots/)

---

# Team Laboratory Evaluations

The following evaluations represent collaborative laboratory work.

### Team Members

- Vaishnavi K
- Shreenidhi Dharwad
- Suhas K

The source programs, observations and execution evidence are retained from the shared team evaluations.

---

## Evaluation 01 — OpenMP vs MPI

### Performance Analysis of Shared-Memory and Message-Passing Paradigms

This evaluation studies the execution of an identical numerical workload using sequential computing, OpenMP and MPI.

Datasets containing **100,000, 1 million and 5 million elements** were processed using varying numbers of threads and processes.

```mermaid
flowchart TD
    A["Input Dataset"] --> B["Sequential"]
    A --> C["OpenMP"]
    A --> D["MPI"]

    B --> E["Single Worker"]

    C --> F["Shared-Memory Threads"]

    D --> G["Distribute Data: MPI Scatterv"]
    G --> H["Independent Local Sums"]
    H --> I["Combine Results: MPI Reduce"]

    E --> J["Compare Results"]
    F --> J
    I --> J

    J --> K["Time, Speedup and Efficiency"]
```

### Learning Outcomes

- Understanding thread-based and process-based parallelism.
- Workload partitioning using MPI collective communication.
- Comparing communication overhead with shared-memory execution.
- Evaluating scalability across dataset sizes.
- Identifying when sequential execution is preferable to parallel execution.

For the five-million-element dataset, OpenMP performed better than MPI in the recorded parallel comparisons, although neither outperformed the sequential baseline.

<div align="center">

![OpenMP vs MPI Comparison](Lab-Evaluation-01-OpenMP-vs-MPI/graphs/execution_time_5M.png)

</div>

[Evaluation README](Lab-Evaluation-01-OpenMP-vs-MPI/README.md) |
[Source Code](Lab-Evaluation-01-OpenMP-vs-MPI/src/) |
[Datasets](Lab-Evaluation-01-OpenMP-vs-MPI/data/) |
[Results](Lab-Evaluation-01-OpenMP-vs-MPI/results/) |
[Graphs](Lab-Evaluation-01-OpenMP-vs-MPI/graphs/)

---

## Evaluation 02 — Sparse Matrix-Vector Multiplication

### GPU Acceleration using Compressed Sparse Row Format

Sparse matrices contain a large proportion of zero-valued elements. Storing and processing these elements explicitly can result in unnecessary memory consumption and computation.

This evaluation investigates the **Compressed Sparse Row (CSR)** representation and compares CPU, scalar CSR and vector CSR implementations.

```mermaid
flowchart LR
    A["Sparse Matrix"] --> B["CSR Representation"]

    B --> C["Nonzero Values"]
    B --> D["Column Indices"]
    B --> E["Row Pointers"]

    C --> F["GPU SpMV Kernel"]
    D --> F
    E --> F

    F --> G["Output Vector"]
```

### Learning Outcomes

- Efficient representation of sparse matrices.
- Mapping irregular computational workloads to CUDA threads.
- Warp-based parallel reductions.
- Scalar and vector CSR implementations.
- Load imbalance caused by unequal nonzero elements per row.
- Numerical verification of sparse computation.

Vector CSR achieved approximately **1.21× speedup over scalar CSR** in the recorded small demonstration. GPU launch overhead made the CPU faster for that tiny workload.

[Evaluation README](Lab-Evaluation-02-Sparse-Matrix-Vector-Multiplication-CSR/README.md) |
[Source Code](Lab-Evaluation-02-Sparse-Matrix-Vector-Multiplication-CSR/src/) |
[Results and Screenshots](Lab-Evaluation-02-Sparse-Matrix-Vector-Multiplication-CSR/results/)

---

# Performance Analysis

The following observations summarize selected within-experiment comparisons from the recorded laboratory results.

| Optimization | Baseline | Improved | Observed Speedup |
|---|---:|---:|---:|
| Pthreads Summation | 0.454422 s | 0.063272 s | **7.18×** |
| OpenMP Summation | 0.454422 s | 0.078773 s | **5.77×** |
| Critical vs Atomic | 0.814849 s | 0.213809 s | **3.81×** |
| Cache-Line Padding | 0.013229 s | 0.005654 s | **2.34×** |
| CUDA Neural Network Forward Pass | 0.992305 ms | 0.146370 ms | **6.78×** |
| Coalesced Matrix Transpose | 0.794950 ms | 0.420411 ms | **1.89×** |
| GPU Workload Double Buffering | 4.012631 s | 1.866310 s | **2.15×** |
| CIFAR-10 Mixed Precision | 5.82 s/epoch | 3.52 s/epoch | **1.65×** |
| MNIST Mixed Precision | 15.43 s/epoch | 11.69 s/epoch | **1.32×** |

These results are specific to the recorded workloads, execution environments, timing scopes and configurations. They should not be interpreted as universal performance guarantees or rankings across unrelated experiments.

---

## Performance Evaluation Metrics

### Speedup

Measures the improvement in execution time compared with a defined baseline.

$$S = \frac{T_{baseline}}{T_{parallel}}$$

### Parallel Efficiency

Measures the effective utilization of available threads or processes.

$$E = \frac{S}{P} \times 100\%$$

Where `P` is the number of workers.

### Amdahl's Law

Describes the theoretical limit of parallel acceleration when part of a program remains sequential.

$$S(P) = \frac{1}{(1-f)+\frac{f}{P}}$$

Where `f` represents the fraction of work that can be parallelized.

### Effective Memory Bandwidth

$$B = \frac{\text{Useful Bytes Processed}}{\text{Execution Time}}$$

### Throughput

$$Q = \frac{\text{Completed Work}}{\text{Execution Time}}$$

These metrics help distinguish raw acceleration from efficient hardware utilization.

GPU utilization, trace-derived busy time and hardware occupancy are separate measurements and must not be treated as interchangeable.

---

# Key Course Learnings

## 01. Algorithmic Parallelism

I learned to identify independent computations, decompose workloads and choose appropriate strategies for distributing work.

Not every algorithm benefits equally from parallel execution. Dependencies, problem size and computational intensity influence the potential acceleration.

## 02. Shared and Distributed Memory Architectures

Working with Pthreads, OpenMP and MPI helped me understand the fundamental distinction between threads sharing memory and processes communicating through explicit messages.

The choice of programming model depends on the hardware architecture, workload and communication requirements.

## 03. Correctness and Concurrency

Parallel execution requires careful management of shared resources.

I explored how race conditions occur and how mutexes, critical sections, atomic operations, reductions and barriers address different synchronization requirements.

Correctness is a prerequisite for meaningful performance optimization.

## 04. Hardware-Aware Programming

Cache behavior, memory locality and data organization influence the performance of parallel programs.

The false-sharing experiments demonstrated that performance bottlenecks can arise from hardware-level interactions even when the algorithm is logically correct.

## 05. GPU Architecture and Kernel Design

CUDA programming helped me understand:

- Grid and block organization.
- GPU threads and warps.
- Global memory, shared memory and registers.
- Host-device communication.
- Mapping mathematical operations to GPU kernels.

The effectiveness of GPU acceleration depends on how well an implementation matches the hardware execution model.

## 06. Memory-Centric Optimization

A computationally optimized algorithm may still be limited by memory transactions.

The transpose and sparse matrix experiments demonstrated the importance of coalesced access, shared-memory tiling, efficient storage formats and workload balancing.

## 07. Profiling-Driven Engineering

One of the most significant learnings from this course is that optimization should be driven by measurements rather than assumptions.

```mermaid
flowchart LR
    A["Implement"] --> B["Validate"]
    B --> C["Benchmark"]
    C --> D["Profile"]
    D --> E["Identify Bottleneck"]
    E --> F["Optimize"]
    F --> G["Revalidate"]
    G --> H["Analyze"]
    H -.-> C
```

NVIDIA profiling tools helped me investigate kernel behavior, memory transfers, scheduling gaps and GPU resource limitations.

## 08. Parallel Computing for Artificial Intelligence

Implementing neural network layers and experimenting with mixed precision demonstrated how parallel computing forms the computational foundation of modern deep learning.

I explored the trade-offs between execution time, numerical precision, memory consumption and model accuracy.

---

# Technical Skills Developed

| Domain | Skills |
|---|---|
| Programming | C, CUDA C/C++, Python |
| CPU Parallelism | Pthreads, OpenMP, synchronization |
| Distributed Computing | MPI collective communication and data distribution |
| Computer Architecture | Cache coherence, false sharing, NUMA |
| GPU Programming | CUDA kernels, thread blocks, shared memory, streams |
| Performance Engineering | Benchmarking, profiling, bandwidth, scalability, throughput |
| Deep Learning | PyTorch, CNN training, automatic mixed precision |
| Numerical Computing | Dense and sparse matrix operations, reductions |
| Data Analysis | Measurement collection, CSV analysis, Matplotlib |
| Engineering Documentation | Reproducible instructions, experimental evidence and technical analysis |

---

# Experimental Environment

## Hardware

| Component | Recorded Configuration |
|---|---|
| CPU | 13th Gen Intel Core i5-13400 |
| Physical CPU Cores | 10 |
| Logical Processors | 16 |
| RAM | Approximately 32 GB |
| GPU | NVIDIA GeForce RTX 5060 Ti |
| GPU Memory | 16 GB class |
| CUDA Compute Capability | 12.0 |

## Software and Development Tools

| Category | Technology |
|---|---|
| Operating Environment | Windows and Ubuntu WSL2 |
| CPU Compiler | GCC |
| GPU Compiler | NVIDIA NVCC |
| CUDA Toolkit | 13.5.37 |
| Host Compiler | Visual Studio C++ Build Tools |
| Parallel Libraries | Pthreads, OpenMP, Open MPI |
| Deep Learning | PyTorch and torchvision |
| GPU Monitoring | NVIDIA-SMI |
| GPU Profiling | Nsight Systems, Nsight Compute, PyTorch Profiler |
| Visualization | Matplotlib |
| Version Control | Git and GitHub |

Historical experiments and team evaluations may use different toolchain versions and hardware environments, as documented in their corresponding READMEs.

---

# Repository Structure

```text
Parallel-GPU-Lab/
│
├── Experiment-01-Matrix-Multiplication/
├── Experiment-02-Multithreading/
├── Experiment-03-Synchronization/
├── Experiment-04-Cache-Coherence-and-NUMA/
├── Experiment-05-Neural-Network-Layers-in-CUDA/
├── Experiment-06-CUDA-Memory-Optimization/
├── Experiment-07-Profiling-and-GPU-Utilization/
├── Experiment-08-Mixed-Precision/
│
├── Lab-Evaluation-01-OpenMP-vs-MPI/
├── Lab-Evaluation-02-Sparse-Matrix-Vector-Multiplication-CSR/
│
├── README.md
├── VERIFICATION.md
└── .gitignore
```

Each individual experiment follows a structured documentation format:

```text
Experiment-XX/
├── README.md
├── RESULTS.md
├── code/
├── screenshots/
├── results/
└── graphs/
```

Each experiment contains its objective, problem statement, theoretical background, implementation, execution instructions, recorded outputs, performance analysis and conclusions.

The team evaluations retain their original source, dataset and result organization.

---

# Getting Started

Clone the repository:

```bash
git clone https://github.com/vaishnavi-212/Parallel-GPU-Lab.git
cd Parallel-GPU-Lab
```

Select the required experiment and follow the compilation and execution instructions available in its README.

### Prerequisites

- GCC compiler for C, Pthreads and OpenMP experiments.
- Open MPI for MPI programs.
- NVIDIA GPU and compatible CUDA Toolkit for CUDA experiments.
- CUDA-enabled PyTorch for profiling and mixed-precision training.
- Python and Matplotlib for performance analysis and graph generation.

CUDA execution requires compatible NVIDIA hardware. CPU-based experiments can be reproduced independently of GPU availability.

---

# Experimental Integrity and Reproducibility

The repository preserves recorded execution outputs, numerical measurements, performance graphs and screenshots.

- Individual experiments contain recorded student execution evidence.
- Both team evaluations contain shared team results and attribution.
- Cache coherence protocol simulation is distinguished from real hardware measurements.
- Historical matrix-multiplication timings are not presented as controlled equal-precision CPU-to-GPU benchmarks.
- Remote NUMA performance was not measured because only one NUMA node was exposed.
- Missing raw profiler exports are documented rather than reconstructed.
- Recorded mixed-precision results are preserved; subsequent source configuration fixes have not been retrained on the GPU.

Refer to the individual experiment documentation and the [Verification Report](VERIFICATION.md) for detailed qualifications. The verification report covers the original eight-experiment archive, before the addition of the team evaluations.

---

# Conclusion

This course provided practical insight into the relationship between algorithms, software execution models and modern hardware architectures.

Through sequential computing, multithreading, distributed processing, CUDA programming, memory optimization and mixed-precision training, I developed a deeper understanding of how computational performance can be improved systematically.

The most important takeaway from this laboratory is that high-performance computing is not simply about executing more threads. It requires the careful integration of **algorithmic parallelism, numerical correctness, memory efficiency, workload distribution and hardware-aware optimization**.

---

<div align="center">

### Parallel & GPU Computing Lab

**Vaishnavi K**

</div>
