# Experiment 03 — Synchronization Mechanisms: Results

Measured on 20 December 2026 in Ubuntu/WSL using GCC, OpenMP and POSIX threads. Compilation used `-O0`. Results are transcribed from the supplied terminal screenshots, not simulated.

## Individual demonstrations

| Demonstration | Threads | Expected | Observed |
|---|---:|---:|---:|
| Race condition | 1 | 10000000 | 10000000 |
| Race condition | 4 | 10000000 | 4231470 |
| Race condition (repeat) | 4 | 10000000 | 2866416 |
| Race condition | 8 | 10000000 | 2236239 |
| Critical | 4 | 10000000 | 10000000 |
| Critical | 8 | 10000000 | 10000000 |
| Atomic | 4 | 10000000 | 10000000 |
| Atomic | 8 | 10000000 | Not visible in standalone capture |
| Semaphore | 2 (program design) | 200000 | 200000 |

The barrier output shows four threads finishing phase 1 before any starts phase 2, in both runs. The source explicitly sets four threads; the environment variable requesting eight does not override the program. Eight-thread barrier behavior was not tested. The standalone atomic eight-thread final count is not visible, but the separate comparison confirms correct atomic execution with eight threads.

## Performance comparison

All times are seconds, single observed measurements. Actual team sizes were verified by the comparison program.

| Threads | None | Critical | Atomic | Lock | Unsynchronized final count |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.005004 | 0.118714 | 0.066913 | 0.114058 | 10000000 |
| 2 | 0.011902 | 0.223530 | 0.173430 | 0.375308 | 5377108 |
| 4 | 0.012978 | 0.650692 | 0.223141 | 0.927925 | 3686236 |
| 8 | 0.016652 | 0.814849 | 0.213809 | 1.437090 | 2536938 |

All critical, atomic and lock runs produced 10,000,000 increments. Unsynchronized runs with 2, 4 and 8 threads were incorrect; the apparent low times are not valid speedups for correct computation.

![Execution time](graphs/execution_time.png)

![Counter correctness](graphs/counter_correctness.png)

## Analysis and conclusion

Atomic was the fastest correct synchronized mechanism at every tested thread count. At eight threads it took 0.213809 s, versus 0.814849 s for critical and 1.437090 s for lock (approximately 3.81 and 6.72 times as fast, respectively). The unsynchronized eight-thread run retained only 25.37% of expected increments. Shared-counter contention limits scaling; adding threads did not improve on the single-thread atomic time. Critical sections and locks support broader protected regions, while atomic is suitable for this simple update. Barrier synchronization enforces phase ordering and the semaphore demonstration protects the shared counter. These conclusions apply to this workload and single measured run per configuration, not general performance rankings.

Raw comparison: [CSV](results/comparison.csv). The six screenshots are original terminal crops, with browser chrome removed; no missing output has been reconstructed.
