# Experiment 01 — Matrix Multiplication: Sequential, OpenMP, MPI and CUDA


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Establishes sequential, shared-memory, distributed-memory and massively parallel GPU implementations of the same mathematical operation.

## Aim

Implement and study matrix multiplication using sequential C, shared-memory parallelism with OpenMP, distributed-memory parallelism with MPI, and GPU parallelism with CUDA. Compare execution time and understand how computation and communication affect performance.

## Problem statement

Multiply two square matrices A and B of order N = 4000 to obtain C.

```text
C[i][j] = sum(A[i][k] * B[k][j]), for k = 0 to N-1
```

All elements of A and B are initialized to 1.0. The expected value of every element of C is N (4000 for the full experiment). Each included implementation checks every output element. The computational complexity is O(N³) and total matrix storage is O(N²); MPI also needs separate input and result buffers on each rank. These inputs are a simple correctness test, not a general numerical-accuracy benchmark.

## Requirements and setup

- Ubuntu (WSL2 is sufficient for sequential, OpenMP and local MPI).
- GCC with OpenMP support, and Open MPI with the development headers.
- NVIDIA GPU, CUDA Toolkit and a supported host C++ compiler for Part D. On the college PC, CUDA Toolkit 13.5.37 and the MSVC host compiler were previously verified with an RTX 5060 Ti (16,311 MiB VRAM).
- The lab's earlier distributed MPI demonstration used one master VM and three worker VMs.
- Current college PC, as previously reported: Intel Core i5-13400 (10 physical cores, 16 logical processors), approximately 31.77 GiB RAM, Ubuntu WSL2, GCC 15.2 and Open MPI 5.0.10.

In the Windows PowerShell terminal, open Ubuntu:

```powershell
cd "$env:USERPROFILE\Desktop\Vaishnavi-ParallelLab\Experiment-01-Matrix-Multiplication"
wsl
```

Then run the following in Ubuntu:

```bash
pwd
gcc --version
nproc
mpicc --showme:version
```

If MPI is not installed on another Ubuntu machine, install it with `sudo apt install openmpi-bin libopenmpi-dev`.

The CPU commands use the same optimization level (-O2) for the three CPU implementations. CUDA uses -O2 as well, but the compiler and precision differ. Temporary CPU executables go in /tmp; CUDA executables go in the Windows temporary folder, keeping the repository free of compiled binaries. Start with N = 128 to check correctness before running N = 4000.

---

## Part A — Sequential matrix multiplication

### Algorithm

1. Allocate and initialize A and B.
2. For each row i and column j, calculate the dot product using a loop over k.
3. Store the sum in C[i][j].
4. Measure elapsed wall-clock time using CLOCK_MONOTONIC.
5. Check all N² result elements and report the time and correctness.

**Source code:** [matrix_sequential.c](code/matrix_sequential.c)

### Compile and execute

```bash
gcc -O2 code/matrix_sequential.c -o /tmp/matrix_sequential
/tmp/matrix_sequential 128
/tmp/matrix_sequential 4000
```

For N = 4000, the included program checks 16,000,000 elements and reports C[0][0] = 4000.00 when validation passes. The original sequential execution evidence below is retained; a repeat run is not required for this submission.

### Original execution screenshots

The following images are from the student's earlier lab execution, not newly generated captures of the included program.

**Original sequential run using -O2: 445.289196 seconds.**

![Original sequential -O2](screenshots/01-sequential-o2.png)

**Separate original run using -O3: 237.019701 seconds.**

![Original sequential -O3](screenshots/02-sequential-o3.png)

### Analysis

The sequential implementation executes the entire triple loop on a single thread. It provides the baseline for measuring parallel speedup. Compiler optimization and memory access patterns can change the elapsed time substantially.

---

## Part B — OpenMP matrix multiplication

### Algorithm

1. Initialize the matrices as in Part A.
2. Create an OpenMP parallel region.
3. Use a static work-sharing loop to assign different rows to different threads.
4. Each thread calculates its assigned rows independently; A and B are shared and read-only, while each result cell has a single writer.
5. Measure wall-clock time with omp_get_wtime(), then validate C.

**Source code:** [matrix_openmp.c](code/matrix_openmp.c)

### Compile and execute

```bash
gcc -O2 -fopenmp code/matrix_openmp.c -o /tmp/matrix_openmp
/tmp/matrix_openmp 128 4
/tmp/matrix_openmp 4000 8
```

For further analysis, run the same size with 1, 2, 4 and 16 threads if available:

```bash
for t in 1 2 4 8 16; do
  /tmp/matrix_openmp 4000 "$t"
done
```

The second argument sets the requested number of threads; the program reports how many actually participated. The original eight-thread OpenMP execution evidence below is retained.

### Original execution screenshots

**Original 8-thread run: 194.828433 seconds.**

![Original OpenMP execution](screenshots/03-openmp-8-threads.png)

**Another original 8-thread run: 207.271682 seconds.**

![Original OpenMP separate execution](screenshots/04-openmp-8-threads-repeat.png)

### Analysis

OpenMP distributes independent rows over threads within one process, limiting explicit communication. The original 8-thread run completed in less recorded time than the original sequential baseline compiled with -O2; precise speedup comparisons require matched code, timer, machine and experiment conditions. More threads may improve throughput, but synchronization, memory bandwidth and scheduling overhead prevent guaranteed linear scaling.

---

## Part C — MPI matrix multiplication

### Algorithm

1. Initialize MPI and identify each process by its rank and hostname.
2. Rank 0 initializes A and B.
3. Split A into equal row blocks with MPI_Scatter. Broadcast all of B with MPI_Bcast.
4. Every rank multiplies its local rows of A by B, producing its own rows of C.
5. Use MPI_Gather to reconstruct C on rank 0.
6. Use MPI_Wtime and MPI_Reduce (maximum elapsed time) to report elapsed communication plus multiplication time; rank 0 verifies every result.

For N = 4000 and four ranks, each rank computes 1000 rows.

**Source code:** [matrix_mpi.c](code/matrix_mpi.c)

**Preliminary point-to-point communication program:** [mpi_send_recv.c](code/mpi_send_recv.c)

### Compile and execute on the college PC (WSL2)

```bash
mpicc -O2 code/mpi_send_recv.c -o /tmp/mpi_send_recv
mpicc -O2 code/matrix_mpi.c -o /tmp/matrix_mpi
mpirun -np 4 hostname
mpirun -np 4 /tmp/mpi_send_recv
mpirun -np 4 /tmp/matrix_mpi 128
mpirun -np 4 /tmp/matrix_mpi 4000
```

The preliminary program sends the integer 10 from rank 0 to rank 1. N must be divisible by the number of ranks. The hostname check reveals whether ranks are running on one machine or on different hosts. On WSL2, four local ranks may all report the same hostname; this is not a four-node cluster.

The original four-VM cluster, MPI communication and result screenshots are retained below. A local MPI run is provided as an alternative demonstration, not a replacement for the historical distributed execution.

### Distributed MPI procedure from the lab manual

For the original multi-VM setup, install the same compatible MPI implementation on all four VMs, configure network hostname resolution and authorized SSH access, and place the compiled programs at the same accessible path on each VM. On the master, the hostfile named `hosts` identifies the intended machines. An editable template is included: [mpi_hosts.example](code/mpi_hosts.example).

```text
master slots=1
worker1 slots=1
worker2 slots=1
worker3 slots=1
```

Before launching the distributed run, identify each VM's IP address with `hostname -I` (on that VM), configure hostnames so they resolve correctly, and check connectivity and authorized SSH from the master:

```bash
for node in worker1 worker2 worker3; do
  ping -c 2 "$node"
  ssh -o BatchMode=yes "$node" hostname
done
```

If SSH requires a password, configure key-based access for your own lab VMs with authorization; never share private keys or passwords in screenshots. Copy the template with `cp code/mpi_hosts.example hosts` and edit the hostnames or slots if your setup differs. After confirming connectivity and the executable on each node, run from the master (use the actual hostfile and common executable path):

```bash
mpirun -np 4 --hostfile hosts hostname
mpirun -np 4 --hostfile hosts /tmp/mpi_send_recv
mpirun -np 4 --hostfile hosts /tmp/matrix_mpi 4000
```

This distributed procedure is distinct from the local WSL2 run. The screenshots below establish the student's earlier virtual cluster work; do not present a new local run as a distributed one.

### Original execution screenshots

**1. Master and three worker VMs**

![MPI virtual machines](screenshots/05-mpi-vm-cluster.png)

**1a. Network connectivity**

![Ping results for all three worker VMs](screenshots/05a-mpi-network-connectivity.png)

**1b. SSH service**

![SSH service status on worker VM](screenshots/05b-mpi-ssh-service.png)

**1c. Passwordless SSH verification**

![SSH hostname checks on each worker VM](screenshots/05c-mpi-passwordless-ssh.png)

**2. MPI installation and compiler verification**

![MPI installation](screenshots/06-mpi-installation.png)

**3. Hostfile with four nodes**

![MPI hostfile](screenshots/07-mpi-hostfile.png)

**4. Rank placement on four hostnames**

![MPI node verification](screenshots/08-mpi-node-verification.png)

**5. Point-to-point communication**

![MPI send and receive](screenshots/09-mpi-send-receive.png)

**6. Matrix multiplication on four VMs — 287.372540 seconds**

![MPI matrix multiplication](screenshots/10-mpi-matrix-multiplication.png)

### Analysis

MPI uses separate address spaces, so the program explicitly transfers the required matrix data. For equal row distribution, each rank performs approximately O(N³/p) arithmetic, where p is the number of ranks. Communication, process startup (not included in the new program's timer), memory transfers and the performance of the slowest rank can limit speedup. A VM cluster may have different CPU, memory and network conditions from a local shared-memory machine.

---

## Part D — CUDA matrix multiplication

### Algorithm

1. Initialize the two matrices on the host and allocate three device matrices using `cudaMalloc()`.
2. Copy A and B to GPU memory using `cudaMemcpy()`.
3. Launch a 2D CUDA kernel with one thread assigned to each output element C[i][j].
4. Each thread calculates a dot product of a row of A and a column of B. Threads outside the matrix boundary return immediately.
5. Copy C back to host memory. Measure the input transfer, kernel, output transfer and total CUDA phase with CUDA events.
6. Check all N² elements and release the memory and events.

**Source code:** [matrix_cuda.cu](code/matrix_cuda.cu)

### CUDA thread and block configuration

| Property | Value for N = 4000 |
| --- | --- |
| Matrix size | 4000 × 4000 |
| Block dimensions | 16 × 16 threads |
| Threads per block | 256 |
| Grid dimensions | 250 × 250 blocks |
| Total launched threads | 16,000,000 |
| Precision | Single precision (FP32), as in the standard reference |
| Expected result | C[i][j] = 4000.00 for every element |

The grid dimensions use ceiling division, so matrices that are not multiples of 16 are also supported. The CUDA kernel is the naive global-memory baseline; tiled/shared-memory optimization belongs to the later CUDA memory experiment.

### Compile and execute (Windows, NVIDIA CUDA)

The GPU experiment was compiled and run on the college PC on 20 December 2026, using the NVIDIA GeForce RTX 5060 Ti (compute capability 12.0), CUDA Toolkit 13.5.37, driver 621.24 and Visual Studio 2026 Developer PowerShell. The initial build failed because `cl.exe` was not on PATH. Loading the x64 MSVC developer environment solved the issue; no reinstallation was needed.

If you are inside WSL, run `exit` to return to PowerShell. If `where.exe cl` cannot locate the compiler, load the installed developer environment using:

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vs\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
where.exe cl
```

Once `cl.exe` is available, compile and run:

```powershell
cd "$env:USERPROFILE\Desktop\Vaishnavi-ParallelLab\Experiment-01-Matrix-Multiplication"
nvidia-smi
nvcc --version
where.exe cl
Get-ChildItem .\code\matrix_cuda.cu
nvcc -O2 -arch=native .\code\matrix_cuda.cu -o "$env:TEMP\matrix_cuda.exe"
Get-Item "$env:TEMP\matrix_cuda.exe"
& "$env:TEMP\matrix_cuda.exe" 128
& "$env:TEMP\matrix_cuda.exe" 4000
nvidia-smi
```

The 128×128 test and the full 4000×4000 experiment both completed successfully on the real GPU. The output shows the actual GPU, grid and block dimensions, all phase timings, and complete element-by-element validation.

### Execution screenshots

The four genuine user-supplied screenshots are cropped to the relevant terminal content, removing remote-desktop browser chrome, unrelated history and unused margins. No execution output or timings have been altered.

**11. CUDA environment — Toolkit 13.5.37**

![CUDA version](screenshots/11-cuda-environment.png)

**12. MSVC environment initialization and successful CUDA compilation**

![Successful CUDA compilation](screenshots/12-cuda-compilation.png)

**13. Actual 128×128 and 4000×4000 results**

![Both CUDA matrix multiplication runs](screenshots/13-cuda-result.png)

**14. NVIDIA GPU verification after execution**

![NVIDIA SMI verification](screenshots/14-cuda-nvidia-smi.png)

### Measured GPU results

| Measurement | 128 × 128 | 4000 × 4000 |
| --- | ---: | ---: |
| Grid dimensions | 8 × 8 | 250 × 250 |
| Block dimensions | 16 × 16 | 16 × 16 |
| Host-to-device transfer (ms) | 0.180288 | 23.020832 |
| Kernel execution (ms) | 0.290048 | 91.808189 |
| Device-to-host transfer (ms) | 0.087136 | 14.210208 |
| **Total CUDA phase (ms)** | **0.557472** | **129.039230** |
| C[0][0] | 128.00 | 4000.00 |
| Elements checked | 16,384 | 16,000,000 |
| Validation | PASS | PASS |

The measured full-size run took 0.129039 seconds for the CUDA phase, including both transfer directions and the kernel. Kernel execution took approximately 71.15% of the measured phase; input and output transfers accounted for approximately 28.85%. The small test is dominated more heavily by fixed overheads. These are individual observed runs, not averages or medians.

The NVIDIA SMI capture verifies the GPU, driver and available memory. Its GPU utilization reading is a snapshot **after** the run, not a measurement of utilization during the kernel.

### Analysis

CUDA assigns independent result elements to GPU threads. This offers massive parallelism, but memory accesses, kernel scheduling and PCIe transfers affect overall time. Kernel time measures GPU arithmetic and memory accesses within the kernel; total CUDA phase includes both input copies, kernel execution and the output copy. CUDA events measure elapsed time along the device stream, excluding host allocation, initialization and final validation; this is not a full application wall-clock measurement.

The total arithmetic complexity remains O(N³); storing three FP32 matrices requires O(N²) memory (approximately 192 MB at N = 4000). The CPU and MPI implementations use double precision while the standard CUDA implementation uses single precision. All-ones inputs give exact integer sums in both precisions, but the mixed precision and different timing scopes prevent a strict equal-precision speedup comparison.

---

## Results and comparison

All four implementations have original student execution evidence. CPU and MPI values below are retained from earlier lab screenshots; CUDA is the actual new run on 20 December 2026.

| Method | Configuration | Recorded time (s) | Verification |
| --- | --- | ---: | --- |
| Sequential | -O2, one CPU thread | 445.289196 | C[0][0] = 4000.00 |
| Sequential | -O3, separate run | 237.019701 | C[0][0] = 4000.00 |
| OpenMP | -O2, 8 threads | 194.828433 | C[0][0] = 4000.00 |
| OpenMP | -O2, 8 threads, separate run | 207.271682 | C[0][0] = 4000.00 |
| MPI | 4 ranks on 4 VMs | 287.372540 | C[0][0] = 4000.00 |
| CUDA | RTX 5060 Ti, FP32, total CUDA phase | 0.129039230 | **PASS: 16,000,000 elements** |
| CUDA | Kernel timing only | 0.091808189 | Same successful full run |

### Performance analysis

- **Sequential:** the earlier -O2 execution establishes the original single-thread reference. The separate -O3 run used a different optimization level; it is not a repeated -O2 measurement.
- **OpenMP:** the recorded eight-thread runs are faster than the selected original -O2 sequential execution. The observed elapsed-time ratio is approximately 2.29× (445.289196 / 194.828433). This is a historical ratio, not a controlled repeated benchmark.
- **MPI:** the four-VM experiment demonstrates distributed-memory execution, with 1000 rows computed per rank and explicit matrix communication. The original MPI time was obtained in a separate virtualized environment, so it should not be interpreted as a controlled comparison against a single-PC run.
- **CUDA:** its new observed total phase is the shortest reported time. A massive number of independent result elements are processed in parallel; transfer costs remain visible in the reported total. The CPU/MPI code uses FP64 while the reference CUDA code uses FP32, and the historical CPU/MPI runs used different systems and timing scopes. A cross-platform speedup derived from these numbers would not be a fair equal-precision performance claim.

For future matched-condition benchmarking, speedup = sequential time / parallel time. CPU parallel efficiency = speedup / thread or rank count × 100%. Run on the same machine, use matching precision and timing boundaries, and repeat runs to report a median. This is not required to reproduce the retained historical execution evidence.

## Conclusion

Sequential matrix multiplication provides a simple baseline. OpenMP parallelizes row computations in shared memory, MPI distributes rows across independent processes and can also operate across multiple machines, and CUDA maps result elements to GPU threads. The student’s original screenshots demonstrate the three CPU approaches, and the new CUDA screenshots verify successful compilation and 16 million correct full-size output elements on the RTX 5060 Ti. The experiment demonstrates the different programming models and illustrates observed performance. Equal-precision speedup requires matched precision, hardware and timing scope.

## References and verification

- Course reference ZIP: `Parallel-and-GPU-Computing-main.zip` (all four matrix multiplication sections used for the algorithm and structure).
- Course manual: `MPI_USING_MATRIX_MULTIPLICATION_CLEAN_MANUAL - Copy (1).pdf`.
- Original student screenshots: `ezyZip.zip` and [student repository](https://github.com/vaishnavi-212/Lab-experiments-5th-semester/tree/main/Parallel-Computing-GPU). Selected original CPU/MPI images are retained unchanged. The four new CUDA screenshots were supplied by the student and cropped only to relevant terminal content; no terminal text or measured values were altered.
- The bundled C sources are newly written to reproduce the methods, with full output validation and a consistent input. Sequential and OpenMP passed a 128×128 smoke test during packaging. MPI could not be compiled in the packaging environment because the MPI development headers were absent; run it in the college PC's previously verified Open MPI environment. CUDA is newly implemented from the reference approach and was compiled and executed successfully by the student on the college PC. The earlier CPU/MPI screenshots document historical lab runs rather than new full-size executions of the repackaged sources; the student elected to retain those original results.

## Results artifacts

[Detailed results](RESULTS.md) · [Measurement CSV](results/measurements.csv)

![CUDA phase timing](graphs/cuda-phase-timing.png)
