# Experiment 02 — Develop Multithreaded Programs Using Parallel Programming Libraries to Understand Thread Creation, Management, and Coordination


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Develops explicit thread management and directive-based parallelism, showing why coordinated updates are essential before measuring speedup.

## Aim

Develop multithreaded C programs with Pthreads and OpenMP to study thread creation, management, work distribution, race conditions, synchronization, coordination, and performance.

## Problem statement

Implement the Pthreads and OpenMP programs in the reference sequence. Demonstrate thread creation and IDs, parallel array summation, an intentionally unsynchronized counter race and its synchronized correction, and an OpenMP barrier. Then compare sequential, Pthreads, and OpenMP execution of the same one-billion-iteration double-precision summation for 1, 2, 4, 6, and 16 threads.

## System configuration

| Component | Configuration |
|---|---|
| Host CPU | Intel Core i5-13400; 10 physical cores, 16 logical processors |
| Host memory | 31.77 GB RAM |
| Operating system | Windows with Ubuntu WSL2 |
| C compiler | GCC 15.2.0 in Ubuntu WSL2 |
| Thread libraries | Pthreads from the WSL Linux C runtime; GCC OpenMP support |
| Build location | Executables go to `/tmp/parallel-lab-exp02`, outside this repository |
| Optimization | `-O2` for most programs and all performance programs; intentional race demonstrations use `-O0` |

The recorded runs were performed on the college PC in Ubuntu WSL2 on 20 December 2026.

## Theory

A thread is an execution path within a process. Pthreads exposes explicit thread creation and joining through `pthread_create()` and `pthread_join()`. A `pthread_mutex_t` protects a shared critical update. OpenMP provides compiler directives for parallel regions, work sharing, reductions, critical sections, and barriers. A data race occurs when concurrent unsynchronized accesses include a write; its observed result and scheduling order are not predictable.

For Part C, the same workload runs in each version:

```c
for (long i = 0; i < 1000000000L; i++) {
    sum += (double)i * 0.000001;
}
```

The mathematical expected sum is `499999999500.00`. Floating-point addition order differs between sequential and parallel reductions, so each program reports the absolute error and checks it against a documented tolerance of 1.0. The timer uses `clock_gettime(CLOCK_MONOTONIC, ...)`. Pthreads timing includes thread creation, work, joins, and partial-sum combination; OpenMP timing includes creation/completion of the parallel region and reduction; sequential timing covers the loop.

Performance metrics:

- `Speedup(p) = sequential_time / parallel_time(p)`
- `Efficiency(p) = Speedup(p) / p × 100%`

Five recorded sequential repetitions establish the baseline mean; the parallel sweeps use one measurement per thread count.

## WSL build setup

From Ubuntu WSL, enter the experiment folder and set a temporary executable directory outside the repository. The `BIN_DIR` variable is used by the compile and run commands in Parts A–C.

```bash
# From the lab root (adjust the path to your extracted folder):
cd Experiment-02-Multithreading
export BIN_DIR=/tmp/parallel-lab-exp02
mkdir -p "$BIN_DIR"
```

## Part A — Pthreads

Compile all five with GCC (the intentionally racy program uses -O0). Run each from the experiment root in WSL after setting `BIN_DIR` as shown in the build setup below.

### 1. Create one thread

**Problem:** Create one additional thread, run its function, and wait for it to finish.

**Algorithm and important functions:** `pthread_create()` starts `thread_function`; `pthread_join()` makes main wait before it prints its completion message.

**Source:** [code/01-pthread/01-thread1.c](code/01-pthread/01-thread1.c)

**Compile:** `gcc -O2 -std=c11 code/01-pthread/01-thread1.c -o "$BIN_DIR/01-thread1" -pthread`

**Run:** `"$BIN_DIR/01-thread1"`

**Screenshot:** [Execution evidence](screenshots/01-pthread/01-thread1-result.png).

**Expected correctness output:** `Hello from the thread!` followed by `Main thread finished.`

### 2. Create four threads with unique IDs

**Problem:** Create four Pthreads and print one distinct ID from each.

**Algorithm and important functions:** Each thread receives a stable ID from the `ids` array. `pthread_create()` launches each function and `pthread_join()` waits for all four. The print order may vary.

**Source:** [code/01-pthread/02-thread2.c](code/01-pthread/02-thread2.c)

**Compile:** `gcc -O2 -std=c11 code/01-pthread/02-thread2.c -o "$BIN_DIR/02-thread2" -pthread`

**Run:** `"$BIN_DIR/02-thread2"`

**Screenshot:** [Execution evidence](screenshots/01-pthread/02-thread2-result.png).

**Expected correctness output:** IDs 1, 2, 3, and 4 each appear once; order is nondeterministic.

### 3. Sum the eight-element array

**Problem:** Sum `{10,20,30,40,50,60,70,80}` using four threads.

**Algorithm and important functions:** Each Pthread sums a disjoint two-element chunk into its own `partial_sums[thread_id]`. Main joins all workers and combines their partial sums. Expected partials are 30, 70, 110, and 150; total is 360.

**Source:** [code/01-pthread/03-thread-sum.c](code/01-pthread/03-thread-sum.c)

**Compile:** `gcc -O2 -std=c11 code/01-pthread/03-thread-sum.c -o "$BIN_DIR/03-thread-sum" -pthread`

**Run:** `"$BIN_DIR/03-thread-sum"`

**Screenshot:** [Execution evidence](screenshots/01-pthread/03-thread-sum-result.png).

**Expected correctness output:** `Total sum = 360`.

### 4. Demonstrate the Pthreads race

**Problem:** Four threads each increment one shared counter 100,000 times without synchronization.

**Algorithm and important functions:** All four worker functions run `++counter` concurrently. This is deliberately incorrect and is a C data race. The observed value can vary and may coincidentally equal 400,000; no particular incorrect value is guaranteed.

**Source:** [code/01-pthread/04-race.c](code/01-pthread/04-race.c)

**Compile:** `gcc -O0 -std=c11 code/01-pthread/04-race.c -o "$BIN_DIR/04-race" -pthread`

**Run:** `"$BIN_DIR/04-race"`

**Screenshot:** [Execution evidence](screenshots/01-pthread/04-race-result.png).

**Expected correctness output:** The program prints expected 400,000 and the actual unsynchronized value. The actual value and order are intentionally nondeterministic.

### 5. Protect the counter with a mutex

**Problem:** Repeat the four-thread counter workload and guarantee 400,000 increments.

**Algorithm and important functions:** `pthread_mutex_lock()` and `pthread_mutex_unlock()` protect each increment. Joining workers completes all work before the final value is checked.

**Source:** [code/01-pthread/05-mutex.c](code/01-pthread/05-mutex.c)

**Compile:** `gcc -O2 -std=c11 code/01-pthread/05-mutex.c -o "$BIN_DIR/05-mutex" -pthread`

**Run:** `"$BIN_DIR/05-mutex"`

**Screenshot:** [Execution evidence](screenshots/01-pthread/05-mutex-result.png).

**Expected correctness output:** Expected and actual counter are both 400,000.

## Part B — OpenMP

### 6. Basic parallel region

**Problem:** Display the thread ID and team size for each worker in a parallel region.

**Algorithm and important functions:** `#pragma omp parallel` forms a team. `omp_get_thread_num()` returns the current ID; `omp_get_num_threads()` returns team size. Output order is not fixed.

**Source:** [code/02-openmp/omp1.c](code/02-openmp/omp1.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/02-openmp/omp1.c -o "$BIN_DIR/omp1"`

**Run:** `"$BIN_DIR/omp1"`

**Screenshot:** [Execution evidence](screenshots/02-openmp/06-omp1-result.png).

**Expected correctness output:** One greeting per thread with IDs from 0 to team size minus 1.

### 7. OpenMP array summation with reduction

**Problem:** Sum the same eight values in parallel.

**Algorithm and important functions:** `#pragma omp parallel for reduction(+:total)` distributes iterations and combines private partial totals safely. `omp_get_thread_num()` identifies which thread handled each element.

**Source:** [code/02-openmp/omp_sum.c](code/02-openmp/omp_sum.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/02-openmp/omp_sum.c -o "$BIN_DIR/omp_sum"`

**Run:** `"$BIN_DIR/omp_sum"`

**Screenshot:** [Execution evidence](screenshots/02-openmp/07-omp-sum-result.png).

**Expected correctness output:** `Total sum = 360`; element processing order may vary.

### 8. Demonstrate the OpenMP race

**Problem:** Four OpenMP threads each increment a shared counter 100,000 times without protection.

**Algorithm and important functions:** `omp_set_num_threads(4)` requests four workers; an OpenMP parallel region performs an intentionally unsynchronized `counter++`. The incorrect result is variable and may coincidentally equal 400,000.

**Source:** [code/02-openmp/omp_race.c](code/02-openmp/omp_race.c)

**Compile:** `gcc -O0 -std=c11 -fopenmp code/02-openmp/omp_race.c -o "$BIN_DIR/omp_race"`

**Run:** `"$BIN_DIR/omp_race"`

**Screenshot:** [Execution evidence](screenshots/02-openmp/08-omp-race-result.png).

**Expected correctness output:** The program prints expected and actual counter values; this race demonstration is intentionally incorrect.

### 9. Correct the OpenMP race with `critical`

**Problem:** Protect the same shared counter and produce the exact total.

**Algorithm and important functions:** `#pragma omp critical(counter_update)` admits one thread at a time to the increment. The completed result is checked after the parallel region.

**Source:** [code/02-openmp/omp_critical.c](code/02-openmp/omp_critical.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/02-openmp/omp_critical.c -o "$BIN_DIR/omp_critical"`

**Run:** `"$BIN_DIR/omp_critical"`

**Screenshot:** [Execution evidence](screenshots/02-openmp/09-omp-critical-result.png).

**Expected correctness output:** Expected and actual counter are both 400,000.

### 10. OpenMP barrier

**Problem:** Ensure every thread completes Stage 1 before any thread starts Stage 2.

**Algorithm and important functions:** Four workers print their Stage 1 message, meet at `#pragma omp barrier`, then print Stage 2. The barrier guarantees all Stage 1 calls finish before any Stage 2 call.

**Source:** [code/02-openmp/omp_barrier.c](code/02-openmp/omp_barrier.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/02-openmp/omp_barrier.c -o "$BIN_DIR/omp_barrier"`

**Run:** `"$BIN_DIR/omp_barrier"`

**Screenshot:** [Execution evidence](screenshots/02-openmp/10-omp-barrier-result.png).

**Expected correctness output:** All four `completed Stage 1` lines precede every `started Stage 2` line; order within each stage may vary.

## Part C — Performance comparison

### Build setup and exact commands

From Ubuntu WSL, change to the mounted experiment directory and put binaries in `/tmp`:

```bash
# From the lab root (adjust the path to your extracted folder):
cd Experiment-02-Multithreading
export BIN_DIR=/tmp/parallel-lab-exp02
mkdir -p "$BIN_DIR"
gcc -O2 -std=c11 code/03-performance/sequential.c -o "$BIN_DIR/sequential" -lm
gcc -O2 -std=c11 code/03-performance/pthread_perf.c -o "$BIN_DIR/pthread_perf" -pthread -lm
gcc -O2 -std=c11 -fopenmp code/03-performance/omp_perf.c -o "$BIN_DIR/omp_perf" -lm
```

The performance sources all use `-O2`. Execute the sequential baseline five times:

```bash
for run in 1 2 3 4 5; do echo "Sequential run $run"; "$BIN_DIR/sequential"; done
```

Run Pthreads at every required thread count:

```bash
for threads in 1 2 4 6 16; do "$BIN_DIR/pthread_perf" "$threads"; done
```

Run OpenMP at every required thread count:

```bash
for threads in 1 2 4 6 16; do "$BIN_DIR/omp_perf" "$threads"; done
```

### Programs, algorithms, and source links

| Program | Algorithm and important functions | Source | Screenshot |
|---|---|---|---|
| Sequential baseline | One double-precision accumulator executes the specified billion-iteration loop. `clock_gettime(CLOCK_MONOTONIC, ...)` brackets computation. | [sequential.c](code/03-performance/sequential.c) | [Execution evidence](screenshots/03-performance/11-sequential-performance.png) |
| Pthreads performance | Divide `[0, 1e9)` into contiguous chunks; last thread receives remainder. Each worker writes its own partial sum. `pthread_create()` and `pthread_join()` manage workers; monotonic wall time includes thread overhead and final combination. | [pthread_perf.c](code/03-performance/pthread_perf.c) | [Execution evidence](screenshots/03-performance/12-pthread-performance.png) |
| OpenMP performance | `#pragma omp parallel for reduction(+:sum)` distributes loop iterations and combines partial sums. Monotonic wall time brackets the parallel region. | [omp_perf.c](code/03-performance/omp_perf.c) | [Execution evidence](screenshots/03-performance/13-openmp-performance.png) |

The performance programs accept one command-line thread-count argument from `{1,2,4,6,16}`. The required mathematical result is 499999999500.00. Each program prints its computed sum, absolute error, tolerance, elapsed time, and validation status. Measured tables and charts are included below and in RESULTS.md.


## Recorded results

Single and multiple thread creation succeeded, both sum programs produced 360, and synchronized counters reached 400,000. Observed unsynchronized Pthreads counts were 113,815, 151,213, and 148,927; OpenMP counts were 100,000, 102,452, and 100,156. The barrier preserved phase order.

Sequential mean: **0.4544224 s** from five runs.

| Threads | Pthreads time (s) | OpenMP time (s) | Pthreads speedup | OpenMP speedup | Pthreads efficiency | OpenMP efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.454794 | 0.453793 | 1.00× | 1.00× | 99.92% | 100.14% |
| 2 | 0.231283 | 0.233525 | 1.96× | 1.95× | 98.24% | 97.30% |
| 4 | 0.146045 | 0.142169 | 3.11× | 3.20× | 77.79% | 79.91% |
| 6 | 0.105320 | 0.104773 | 4.31× | 4.34× | 71.91% | 72.29% |
| 16 | 0.063272 | 0.078773 | 7.18× | 5.77× | 44.89% | 36.05% |


![Execution time comparison](graphs/execution-time-comparison.png)

## Analysis and conclusion

Both libraries scaled on this workload. Pthreads reached 7.18× and OpenMP 5.77× at 16 threads; efficiency fell with additional threads. The observed errors were within tolerance; explicit final PASS lines for three captures were not visible. Single measurements per parallel setting do not establish a general library ranking.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [01-thread1.c](code/01-pthread/01-thread1.c)
- [02-thread2.c](code/01-pthread/02-thread2.c)
- [03-thread-sum.c](code/01-pthread/03-thread-sum.c)
- [04-race.c](code/01-pthread/04-race.c)
- [05-mutex.c](code/01-pthread/05-mutex.c)
- [omp1.c](code/02-openmp/omp1.c)
- [omp_barrier.c](code/02-openmp/omp_barrier.c)
- [omp_critical.c](code/02-openmp/omp_critical.c)
- [omp_race.c](code/02-openmp/omp_race.c)
- [omp_sum.c](code/02-openmp/omp_sum.c)
- [omp_perf.c](code/03-performance/omp_perf.c)
- [pthread_perf.c](code/03-performance/pthread_perf.c)
- [sequential.c](code/03-performance/sequential.c)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 thread1 result**

![01 thread1 result](screenshots/01-pthread/01-thread1-result.png)

**02 thread2 result**

![02 thread2 result](screenshots/01-pthread/02-thread2-result.png)

**03 thread sum result**

![03 thread sum result](screenshots/01-pthread/03-thread-sum-result.png)

**04 race result**

![04 race result](screenshots/01-pthread/04-race-result.png)

**05 mutex result**

![05 mutex result](screenshots/01-pthread/05-mutex-result.png)

**06 omp1 result**

![06 omp1 result](screenshots/02-openmp/06-omp1-result.png)

**07 omp sum result**

![07 omp sum result](screenshots/02-openmp/07-omp-sum-result.png)

**08 omp race result**

![08 omp race result](screenshots/02-openmp/08-omp-race-result.png)

**09 omp critical result**

![09 omp critical result](screenshots/02-openmp/09-omp-critical-result.png)

**10 omp barrier result**

![10 omp barrier result](screenshots/02-openmp/10-omp-barrier-result.png)

**11 sequential performance**

![11 sequential performance](screenshots/03-performance/11-sequential-performance.png)

**12 pthread performance**

![12 pthread performance](screenshots/03-performance/12-pthread-performance.png)

**13 openmp performance**

![13 openmp performance](screenshots/03-performance/13-openmp-performance.png)


</details>

<details>
<summary>Performance visualizations</summary>

**execution time comparison**

![execution time comparison](graphs/execution-time-comparison.png)

**parallel efficiency**

![parallel efficiency](graphs/parallel-efficiency.png)

**speedup comparison**

![speedup comparison](graphs/speedup-comparison.png)


</details>
