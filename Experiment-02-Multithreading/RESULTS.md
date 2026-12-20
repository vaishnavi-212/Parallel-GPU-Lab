# Experiment 02 — Multithreading: Observations and Results

All screenshots below are cropped from the actual terminal captures supplied by the student. Compilation and execution took place on the college PC on 20 December 2026, in Ubuntu WSL2 on Windows. No reference screenshots or timings are used.

## Part A — Pthreads

| Program | Observation |
|---|---|
| Single thread | Printed `Hello from the thread!`. |
| Four threads | All four thread messages appeared, followed by `All four threads finished.`. |
| Parallel sum | Partial sums: 30, 70, 110 and 150; total = 360. |
| Race condition | Expected counter = 400000; recorded counters = 113815, 151213, 148927. |
| Mutex | Expected and actual counters both = 400000. |

### 01 — Single thread

![Single thread](screenshots/01-pthread/01-thread1-result.png)

### 02 — Multiple threads

![Four threads](screenshots/01-pthread/02-thread2-result.png)

### 03 — Parallel sum

![Pthreads sum](screenshots/01-pthread/03-thread-sum-result.png)

### 04 — Race condition

![Pthreads race](screenshots/01-pthread/04-race-result.png)

### 05 — Mutex synchronization

![Pthreads mutex](screenshots/01-pthread/05-mutex-result.png)

The unsynchronized counter updates interfere with each other, producing incorrect results in these runs. A mutex serializes access to the shared counter and restores the expected result.

## Part B — OpenMP

| Program | Observation |
|---|---|
| Parallel region | 16 threads printed their IDs (0–15), in scheduling-dependent order. |
| Reduction | Four threads processed eight values; total = 360. |
| Race condition | Expected counter = 400000; recorded counters = 100000, 102452, 100156. |
| Critical section | Expected and actual counters both = 400000. |
| Barrier | All four threads completed Stage 1 before any began Stage 2. |

### 06 — OpenMP parallel region

![OpenMP threads](screenshots/02-openmp/06-omp1-result.png)

### 07 — Parallel reduction

![OpenMP sum](screenshots/02-openmp/07-omp-sum-result.png)

### 08 — Race condition

![OpenMP race](screenshots/02-openmp/08-omp-race-result.png)

### 09 — Critical section

![OpenMP critical](screenshots/02-openmp/09-omp-critical-result.png)

### 10 — Barrier

![OpenMP barrier](screenshots/02-openmp/10-omp-barrier-result.png)

The reduction combines thread-local contributions, the critical section protects a shared update, and the barrier enforces the ordering between the two stages. The thread order and results of unsynchronized races are not guaranteed.

## Part C — Performance comparison

**Problem:** Compare sequential, Pthreads and OpenMP execution of the same summation workload. The expected result is 499999999500.00; the programs report an absolute-error tolerance of 1.00. All displayed numeric errors are within this tolerance.

**Environment:** Intel Core i5-13400 (10 physical cores, 16 logical processors), Ubuntu WSL2, GCC. The performance programs were compiled with `-O2`. Five sequential runs and one observed parallel run per thread count were used.

### 11 — Sequential execution

![Sequential measurements](screenshots/03-performance/11-sequential-performance.png)

| Run | Execution time (s) |
|---:|---:|
| 1 | 0.450762 |
| 2 | 0.449018 |
| 3 | 0.455519 |
| 4 | 0.460767 |
| 5 | 0.456046 |
| **Mean** | **0.4544224** |

All five displayed sequential sums agree with the expected sum and show zero absolute error.

### 12 — Pthreads performance

![Pthreads performance](screenshots/03-performance/12-pthread-performance.png)

### 13 — OpenMP performance

![OpenMP performance](screenshots/03-performance/13-openmp-performance.png)

### Measured execution time and calculated metrics

The sequential mean is the common baseline for both approaches.

- Speedup = mean sequential time / parallel time.
- Efficiency (%) = speedup / thread count × 100.

| Threads | Pthreads time (s) | OpenMP time (s) | Pthreads speedup | OpenMP speedup | Pthreads efficiency | OpenMP efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.454794 | 0.453793 | 1.00× | 1.00× | 99.92% | 100.14% |
| 2 | 0.231283 | 0.233525 | 1.96× | 1.95× | 98.24% | 97.30% |
| 4 | 0.146045 | 0.142169 | 3.11× | 3.20× | 77.79% | 79.91% |
| 6 | 0.105320 | 0.104773 | 4.31× | 4.34× | 71.91% | 72.29% |
| 16 | 0.063272 | 0.078773 | 7.18× | 5.77× | 44.89% | 36.05% |

The parallel absolute errors shown for each approach are 0, 0.000183, 0, 0.000061 and 0 at 1, 2, 4, 6 and 16 threads, respectively. The final explicit PASS line is not visible for sequential run 5 and for the 16-thread runs; in each of those captures the displayed error is zero, which meets the reported tolerance.

### Execution time

![Execution time comparison](graphs/execution-time-comparison.png)

### Speedup

![Speedup comparison](graphs/speedup-comparison.png)

### Parallel efficiency

![Parallel efficiency](graphs/parallel-efficiency.png)

## Analysis and conclusion

Both models reduced execution time as thread count increased. Pthreads with 16 threads achieved the fastest observed time (0.063272 s, 7.18× speedup); OpenMP with 16 threads achieved 0.078773 s and 5.77× speedup. OpenMP was slightly faster at 4 and 6 threads in these measurements. Efficiency declined at higher thread counts, consistent with parallel overhead and limited hardware resources, although the experiment does not isolate their individual effects. The marginally above-100% OpenMP efficiency at one thread reflects small timing differences relative to the averaged baseline and should not be interpreted as a proven superlinear scaling result.

The race-condition tests demonstrate the need for synchronization, while the mutex, critical-section, reduction and barrier tests show mechanisms for obtaining correct results. Pthreads gives explicit thread management; OpenMP makes parallel regions and reductions easier to express. The single measurement per parallel configuration is sufficient for a demonstration but not for a statistical ranking of the two libraries.
