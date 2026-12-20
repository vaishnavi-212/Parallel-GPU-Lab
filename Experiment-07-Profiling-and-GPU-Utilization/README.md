# Experiment 07 — Profiling and GPU Utilization


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Uses profiler evidence to locate idle gaps and verify actual copy/compute overlap instead of relying only on overall runtime.

## Aim

Profile a GPU batch workload to locate idle time and transfer overhead, then test whether pinned host memory, two CUDA streams, and double buffering allow data movement to overlap computation.

## Official problem statement

The Experiment 07 manual requires a baseline and optimized GPU workload, timeline profiling, GPU-utilization sampling, kernel classification using arithmetic intensity and the GPU ridge point, and a comparison of runtime and overlap. The baseline uses pageable host memory, blocking copies, and one stream. The optimized path uses pinned host memory, separate copy and compute streams, two device buffers, and CUDA events to protect buffer reuse.

## Objectives

- Capture CPU/GPU timelines for both workload modes and identify transfers, kernels, and idle gaps.
- Sample device utilization and memory use with `nvidia-smi`.
- Compare total runtime, per-batch time, throughput, utilization, kernel activity, transfer overlap, and output correctness.
- Calculate arithmetic intensity for GEMM and elementwise/reduction operations and compare it with the RTX 5060 Ti ridge point using authoritative peak specifications.
- Use Nsight Systems and Nsight Compute when available to inspect timelines and kernel metrics. Clearly distinguish measured counters from estimates.

## Hardware and software

| Component | Detected or specified configuration |
|---|---|
| CPU | Intel Core i5-13400, 16 logical processors |
| Memory | Approximately 32 GB system RAM |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB VRAM (reported workstation configuration) |
| OS / Python | Windows; Python 3.12 accessible with `py` |
| Nsight Systems | Installed; CLI version 2026.5.2.323-265239015215v0 |
| Nsight Compute | Installed; CLI version 2026.4.0.0 |
| PyTorch package used in recorded GPU runs | `2.14.1+cu132` |
| PyTorch CUDA support | CUDA 13.2 build; available; RTX 5060 Ti detected |

The workload requires Python 3.9+, a CUDA-enabled PyTorch build, an NVIDIA driver, `nvidia-smi`, and sufficient free GPU memory. Perfetto or Chrome trace viewer is used to inspect Chrome trace JSON. Nsight tools are optional in the manual. The initial CPU-only installation was replaced before the recorded CUDA execution. The CUDA-enabled build above is the one shown in the actual evidence.

## Theory

### Baseline and optimization

The baseline sends each pageable host batch to the GPU, computes, and copies the output back with blocking operations. These steps serialize. Pageable memory can require a staging copy and does not provide the same direct asynchronous DMA behavior as page-locked memory.

The optimized path pins the host input and output storage, queues copies on a copy stream, runs computations on a compute stream, and alternates between two device input buffers. CUDA events prevent a buffer from being overwritten before its computation finishes and prevent compute from reading a buffer before its copy finishes. Whether copy/compute overlap actually occurs depends on device and driver support and must be confirmed in the timeline.

The common workload is repeated GEMM, ReLU, elementwise multiply/add, and row reduction. Defaults match the manual: 200 batches, each `16384 x 1024` float32 elements, three repeated compute rounds per batch, and 10 batches in each profiler trace. The baseline and optimized inputs and weights are generated deterministically from the same seeds.

### Arithmetic intensity and bottleneck classification

Arithmetic intensity is:

\[
AI = \frac{\text{floating-point operations}}{\text{bytes transferred from GPU memory}},
\qquad Ridge = \frac{Peak\ FP32\ FLOP/s}{Peak\ memory\ bandwidth}.
\]

Compare AI with the **RTX 5060 Ti's own** peak specifications when classifying kernels. Do not reuse the manual's illustrative GPU ridge point. The GEMM estimate in the manual is approximately 249 FLOP/byte under its stated byte-count assumptions. Elementwise operations and reduction are expected to have lower arithmetic intensity. The analyzer's kernel-name category is only a hint; final classification should show the formula and assumptions.

### What each metric means

- **End-to-end runtime, per-batch time, throughput:** measured by the workload with a host monotonic timer around the complete run and synchronization.
- **GPU kernel and copy durations/overlap:** observed from PyTorch Profiler or Nsight Systems trace events.
- **`nvidia-smi` utilization:** sampled device-level utilization percentage and memory use. Its sampled monitoring interval is coarse and is not equivalent to the trace's kernel-busy ratio.
- **Trace busy/window:** union of kernel-active intervals divided by the span of GPU kernel/copy events. This is a trace-derived estimate, not a hardware utilization counter.
- **Occupancy and memory throughput:** use Nsight Compute counter reports where collection is supported. These are measured profiler counters. Do not label occupancy inferred from block size as measured occupancy.
- **Arithmetic intensity and ridge-point classification:** calculated estimates, with the byte/FLOP assumptions documented; not direct profiler counters.

## Programs and algorithms

### 1. `gpu_workload.py`

[Source: GPU workload and timing program](code/gpu_workload.py)

`--mode baseline` uses pageable input tensors and blocking default-stream copies. `--mode optimized` uses pinned host tensors, copy and compute streams, double-buffered device inputs, event dependencies, and asynchronous output copies into pinned host storage. Both execute the same deterministic operation sequence and print actual GPU identity, total time, per-batch time, throughput, and checksum.

`--mode compare` runs both paths and checks the resulting tensors elementwise with `rtol=1e-5`, `atol=1e-6`; it prints maximum absolute error and PASS/FAIL. Runtime speedup is baseline elapsed time divided by optimized elapsed time. Run compare separately from the individual profiled runs so each mode can receive its own trace.

With `--profile`, PyTorch Profiler writes `trace_baseline.json` or `trace_optimized.json` to the selected output directory and prints a CUDA-time operator summary. The source does not generate benchmark values until manually executed.

### 2. `analyze_trace.py`

[Source: profiler trace analyzer](code/analyze_trace.py)

Reads PyTorch Chrome trace JSON and summarizes the union of kernel intervals, copy intervals, their overlap, observed event-window span, and kernel gaps longer than 50 microseconds. It prints kernel names and a name-based classification hint. Its utilization figure is explicitly a trace-derived kernel-busy/window estimate. Use `nvidia-smi` for the separate sampled utilization series and Nsight Compute for supported occupancy/throughput counters.

## Windows CMD setup and execution

Run commands from this experiment folder in **Command Prompt (CMD)**. Python is invoked through the Windows launcher. Before attempting the workload, check the dependency state:

```cmd
py -3.12 --version
py -3.12 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable')"
nvidia-smi
```

Check for a CUDA-enabled build before running. The recorded runs used PyTorch 2.14.1+cu132.

Create a temporary destination for traces and profiler reports (outside this repository):

```cmd
if not exist "%TEMP%\parallel-lab-exp07" mkdir "%TEMP%\parallel-lab-exp07"
```

Run the correctness comparison:

```cmd
py -3.12 code\gpu_workload.py --mode compare --batches 200 --rows 16384 --cols 1024 --reps 3 --output-dir "%TEMP%\parallel-lab-exp07"
```

### Baseline utilization and trace

Open a second CMD window and start sampling; leave it running during the workload, then press **Ctrl+C**:

```cmd
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -lms 200 > "%TEMP%\parallel-lab-exp07\smi_baseline.csv"
```

In the workload CMD window:

```cmd
py -3.12 code\gpu_workload.py --mode baseline --profile --batches 200 --rows 16384 --cols 1024 --reps 3 --profile-batches 10 --output-dir "%TEMP%\parallel-lab-exp07"
py -3.12 code\analyze_trace.py "%TEMP%\parallel-lab-exp07\trace_baseline.json"
```

### Optimized utilization and trace

In the second CMD window, use a separate log filename and press **Ctrl+C** after the run:

```cmd
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -lms 200 > "%TEMP%\parallel-lab-exp07\smi_optimized.csv"
```

In the workload CMD window:

```cmd
py -3.12 code\gpu_workload.py --mode optimized --profile --batches 200 --rows 16384 --cols 1024 --reps 3 --profile-batches 10 --output-dir "%TEMP%\parallel-lab-exp07"
py -3.12 code\analyze_trace.py "%TEMP%\parallel-lab-exp07\trace_baseline.json" "%TEMP%\parallel-lab-exp07\trace_optimized.json"
```

Open the two JSON traces in Perfetto (`https://ui.perfetto.dev`) and inspect several batches. Record whether the optimized copy and compute rows actually overlap. Do not infer overlap from runtime alone.

### Optional Nsight Systems commands

Nsight Systems is installed at the following path. These commands produce report files under `%TEMP%` and do not put profiling artifacts in the repository:

```cmd
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" profile --trace=cuda,nvtx,osrt --output "%TEMP%\parallel-lab-exp07\nsys_baseline" py -3.12 code\gpu_workload.py --mode baseline --batches 20 --rows 16384 --cols 1024 --reps 1 --output-dir "%TEMP%\parallel-lab-exp07"
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" profile --trace=cuda,nvtx,osrt --output "%TEMP%\parallel-lab-exp07\nsys_optimized" py -3.12 code\gpu_workload.py --mode optimized --batches 20 --rows 16384 --cols 1024 --reps 1 --output-dir "%TEMP%\parallel-lab-exp07"
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "%TEMP%\parallel-lab-exp07\nsys_baseline.nsys-rep"
"C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "%TEMP%\parallel-lab-exp07\nsys_optimized.nsys-rep"
```

Use the Nsight Systems GUI to inspect the resulting `.nsys-rep` timeline and copy/kernel overlap. These Nsight runs use a shorter workload to keep profiling overhead manageable; report them separately from the manual's 200-batch timing.

### Optional Nsight Compute commands

Nsight Compute CLI is installed at this path. The `basic` section set requests supported launch, occupancy, and throughput summaries; actual collected sections depend on the GPU, driver, and Windows display-driver mode. Profiling changes runtime, so do not use these runs as the baseline/optimized end-to-end timing.

```cmd
"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\target\windows-desktop-win7-x64\ncu.exe" --set basic --target-processes all --export "%TEMP%\parallel-lab-exp07\ncu_baseline" py -3.12 code\gpu_workload.py --mode baseline --batches 2 --rows 16384 --cols 1024 --reps 1 --output-dir "%TEMP%\parallel-lab-exp07"
"C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.4.0\target\windows-desktop-win7-x64\ncu.exe" --set basic --target-processes all --export "%TEMP%\parallel-lab-exp07\ncu_optimized" py -3.12 code\gpu_workload.py --mode optimized --batches 2 --rows 16384 --cols 1024 --reps 1 --output-dir "%TEMP%\parallel-lab-exp07"
```

Inspect available occupancy and memory-throughput metrics in the actual NCU output/report. If the tool reports that a metric is unsupported or unavailable, record that limitation rather than substituting theoretical occupancy. Nsight Compute may serialize/replay kernels and can perturb execution; treat those results as kernel diagnostics only.



## Objective
Profile a GPU workload, identify transfer and execution bottlenecks, and compare baseline and optimized execution.

## Environment
NVIDIA GeForce RTX 5060 Ti; Windows; Python 3.12; PyTorch 2.14.1+cu132; CUDA build 13.2. Workload: 200 batches, 16384 × 1024 FP32, three GEMM repetitions per batch. PyTorch traces cover 10 batches; Nsight Compute profiles one selected kernel launch.

## Measured comparison
| Metric | Baseline | Optimized |
|---|---:|---:|
| End-to-end time (s) | 4.012631 | 1.86631 |
| Time per batch (ms) | 20.063154 | 9.331552 |
| Throughput (batches/s) | 49.842612 | 107.16331 |
| Trace activity window (ms) | 207.901 | 107.32 |
| Kernel busy/window (%) | 43.45 | 87.48 |
| Copy/kernel overlap (ms) | 0 | 40.078 |
| Kernel gaps >50 us (count) | 9 | 0 |
| Copy intervals union (ms) | 109.875 | 50.628 |

End-to-end speedup: **2.150034×**. Runtime reduction: **53.49%**. Numerical comparison PASS (rtol=1e-5, atol=1e-6); maximum absolute error 0; matching checksum 4.198829680774e+09.

## Profiling observations
- Baseline host-to-device copy time in the trace: 109.809 ms (pageable); optimized: 50.557 ms (pinned).
- Copy/kernel overlap increased to 40.078 ms and gaps above 50 microseconds fell from nine to zero.
- NVIDIA-SMI optimized active samples reached 100% GPU utilization; this is sampled device activity, not occupancy or the trace-derived busy fraction. No full-run average is claimed.
- Nsight Systems CUDA API, kernel and memory summaries were generated. GEMM accounted for 65.2% of reported kernel time in that capture.
- Nsight Compute: selected GEMM kernel duration 2.07 ms, 128 threads/block, 1024 blocks, 131072 threads, 36 SMs, 200 registers/thread. Compute throughput 79.06%, memory throughput 56.38%, theoretical occupancy 16.67%, achieved occupancy 16.50%. Register usage limits occupancy. Compute throughput exceeds memory throughput for this kernel; this does not establish a universal bottleneck for every workload.

## Limitations
CPU sampling/context-switch tracing was disabled by permissions in the Nsight Systems capture; unavailable report categories were skipped. Initial Nsight Compute kernel filter and permissions attempts failed; the administrator rerun succeeded. The profiler's estimated local speedup is not a measured improvement. Raw JSON traces, full utilization CSV and binary Nsight reports were not supplied; CSVs here are transcribed summary measurements, not raw logs. Screenshots are cropped original captures; monitoring captures retain chronological order and may overlap.

## Conclusion
Pinned transfers and overlapping copy with computation improved end-to-end throughput while preserving numerical results. The measured speedup is 2.15× on this workload and hardware.

## Evidence
See `screenshots/`, `graphs/`, and `results/` for terminal evidence, charts and transcribed measurements.

## Arithmetic-intensity interpretation

For a 16384 × 1024 matrix multiplied by a 1024 × 1024 weight matrix, an idealized FP32 GEMM counts 2MNK FLOPs and 4(MK + KN + MN) minimum bytes, yielding about 248 FLOP/byte (one read of each input and one output write). This is an estimate, not a measured DRAM traffic counter. A separate elementwise add performs roughly one FLOP per two reads and one write (about 0.083 FLOP/byte in FP32); fusion or caching changes this estimate. The measured NCU throughput counters support a compute-heavy interpretation for the selected GEMM; no ridge-point numerical value is asserted without a verified peak specification. The original raw JSON files and GUI timeline captures were not supplied.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [analyze_trace.py](code/analyze_trace.py)
- [gpu_workload.py](code/gpu_workload.py)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 gpu environment**

![01 gpu environment](screenshots/01_gpu_environment.png)

**02 initial setup**

![02 initial setup](screenshots/02_initial_setup.png)

**03 profiler setup**

![03 profiler setup](screenshots/03_profiler_setup.png)

**04 baseline profiler**

![04 baseline profiler](screenshots/04_baseline_profiler.png)

**05 monitoring setup**

![05 monitoring setup](screenshots/05_monitoring_setup.png)

**06 utilization monitoring 5 25 53**

![06 utilization monitoring 5 25 53](screenshots/06_utilization_monitoring_5-25-53.png)

**07 utilization monitoring 5 26 13**

![07 utilization monitoring 5 26 13](screenshots/07_utilization_monitoring_5-26-13.png)

**08 utilization monitoring 5 26 26**

![08 utilization monitoring 5 26 26](screenshots/08_utilization_monitoring_5-26-26.png)

**09 utilization monitoring 5 26 40**

![09 utilization monitoring 5 26 40](screenshots/09_utilization_monitoring_5-26-40.png)

**10 utilization monitoring 5 26 51**

![10 utilization monitoring 5 26 51](screenshots/10_utilization_monitoring_5-26-51.png)

**11 utilization monitoring 5 27 02**

![11 utilization monitoring 5 27 02](screenshots/11_utilization_monitoring_5-27-02.png)

**12 utilization monitoring 5 27 12**

![12 utilization monitoring 5 27 12](screenshots/12_utilization_monitoring_5-27-12.png)

**13 utilization monitoring 5 27 24**

![13 utilization monitoring 5 27 24](screenshots/13_utilization_monitoring_5-27-24.png)

**14 utilization monitoring 5 27 33**

![14 utilization monitoring 5 27 33](screenshots/14_utilization_monitoring_5-27-33.png)

**15 utilization monitoring 5 27 44**

![15 utilization monitoring 5 27 44](screenshots/15_utilization_monitoring_5-27-44.png)

**16 utilization monitoring 5 27 52**

![16 utilization monitoring 5 27 52](screenshots/16_utilization_monitoring_5-27-52.png)

**17 optimized utilization**

![17 optimized utilization](screenshots/17_optimized_utilization.png)

**18 workload timings**

![18 workload timings](screenshots/18_workload_timings.png)

**19 optimized profiler**

![19 optimized profiler](screenshots/19_optimized_profiler.png)

**20 trace analysis**

![20 trace analysis](screenshots/20_trace_analysis.png)

**21 numerical comparison**

![21 numerical comparison](screenshots/21_numerical_comparison.png)

**22 nsight systems capture**

![22 nsight systems capture](screenshots/22_nsight_systems_capture.png)

**23 nsight cuda api**

![23 nsight cuda api](screenshots/23_nsight_cuda_api.png)

**24 nsight kernels memory**

![24 nsight kernels memory](screenshots/24_nsight_kernels_memory.png)

**25 nsight compute initial attempt**

![25 nsight compute initial attempt](screenshots/25_nsight_compute_initial_attempt.png)

**26 nsight compute throughput**

![26 nsight compute throughput](screenshots/26_nsight_compute_throughput.png)

**27 nsight compute occupancy**

![27 nsight compute occupancy](screenshots/27_nsight_compute_occupancy.png)


</details>

<details>
<summary>Performance visualizations</summary>

**01 end to end time**

![01 end to end time](graphs/01_end-to-end_time.png)

**03 throughput**

![03 throughput](graphs/03_throughput.png)

**05 kernel busy window**

![05 kernel busy window](graphs/05_kernel_busy_window.png)

**05 kernel counters**

![05 kernel counters](graphs/05_kernel_counters.png)

**06 copy kernel overlap**

![06 copy kernel overlap](graphs/06_copy_kernel_overlap.png)


</details>
