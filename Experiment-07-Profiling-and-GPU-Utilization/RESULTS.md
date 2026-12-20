# Experiment 07 — Profiling and GPU Utilization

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
