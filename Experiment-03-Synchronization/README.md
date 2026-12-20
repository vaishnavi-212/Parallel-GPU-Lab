# Experiment 03 — Analysis of Synchronization Mechanisms in Parallel Programs


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Shows the trade-off between correctness, contention, synchronization overhead and phase ordering.

## Aim

Study correctness and execution time for shared-variable updates using no synchronization, OpenMP critical sections, OpenMP atomic updates, OpenMP locks, barriers, and a POSIX binary semaphore.

## Problem statement

Use OpenMP to increment a shared counter 10,000,000 times with and without synchronization. Observe the race and verify correctness using critical and atomic mechanisms. Demonstrate phase ordering with a barrier. Use a binary POSIX semaphore to protect two Pthreads that each increment a shared counter 100,000 times. Finally, compare None, Critical, Atomic, and OpenMP Lock for 1, 2, 4, and 8 threads using 10,000,000 increments per configuration, timing each run with `omp_get_wtime()` and checking actual OpenMP team sizes.

## Hardware and software requirements

| Component | Configuration |
|---|---|
| Processor | Intel Core i5-13400; 10 physical cores, 16 logical processors |
| Operating system | Windows with Ubuntu WSL2 |
| Compiler | GCC 15.2.0 in Ubuntu WSL2 |
| Parallel runtime | GCC OpenMP (`libgomp`) |
| Thread and semaphore APIs | POSIX Pthreads and POSIX semaphores provided by the WSL Linux runtime |
| Executables | Built in `/tmp/exp03-sync`, outside the repository |

The recorded runs used GCC, OpenMP and POSIX threads on Ubuntu WSL2 on 20 December 2026.

## Synchronization theory

- **Race condition:** `counter++` is a read-modify-write sequence. Concurrent unsynchronized updates can overwrite one another. The observed final count and interleaving vary; a run can even reach the expected count by chance.
- **Critical section:** `#pragma omp critical` allows one OpenMP thread at a time through the protected block. It can protect a larger block of code.
- **Atomic update:** `#pragma omp atomic update` makes the single counter update indivisible. It is appropriate for a simple shared update.
- **Barrier:** `#pragma omp barrier` makes threads wait until every member of the team arrives. It separates phases; it does not itself protect a variable.
- **Binary semaphore:** A POSIX semaphore initialized to 1 permits one thread at a time to enter the protected update. `sem_wait()` acquires/decrements it and `sem_post()` releases/increments it.
- **OpenMP lock:** `omp_init_lock()`, `omp_set_lock()`, and `omp_unset_lock()` provide explicit lock control. `omp_destroy_lock()` releases lock resources when finished.

The comparison uses `Correctness = Correct` when final count equals 10,000,000 and `INCORRECT` otherwise. It calls `omp_set_dynamic(0)` and preflights the actual team size for 1, 2, 4, and 8 threads; it aborts if the OpenMP runtime does not create the requested size. The unsynchronized mechanism remains intentionally racy.

## Build setup

Open Ubuntu WSL and run these setup commands from the workspace:

```bash
# From the lab root (adjust the path to your extracted folder):
cd Experiment-03-Synchronization
export BIN_DIR=/tmp/exp03-sync
mkdir -p "$BIN_DIR"
```

The compile commands use `-O0` consistently, including the mechanism comparison, as required by the manual.

## Program 1 — Race condition

**Algorithm:** An OpenMP parallel-for distributes 10,000,000 iterations. Every iteration increments the same `long` without synchronization. The program prints requested thread count, expected count, and actual count. The actual value may vary.

**Source:** [code/race.c](code/race.c)

**Compile:** `gcc -O0 -std=c11 -fopenmp code/race.c -o "$BIN_DIR/race"`

**Run:** `OMP_NUM_THREADS=4 "$BIN_DIR/race"`

**Expected observation:** Expected count is 10,000,000. Actual value is not predictable; do not treat any specific lower value as guaranteed.

**Screenshot:** [Execution evidence](screenshots/01_race_condition.png).

## Program 2 — Critical section

**Algorithm:** The same 10,000,000-iteration parallel-for encloses each increment in `#pragma omp critical(counter_update)`. The program compares actual and expected count and exits unsuccessfully if they differ.

**Source:** [code/critical.c](code/critical.c)

**Compile:** `gcc -O0 -std=c11 -fopenmp code/critical.c -o "$BIN_DIR/critical"`

**Run:** `OMP_NUM_THREADS=4 "$BIN_DIR/critical"`

**Expected correctness:** Actual counter equals 10,000,000.

**Screenshot:** [Execution evidence](screenshots/02_critical_section.png).

## Program 3 — Atomic operation

**Algorithm:** OpenMP distributes 10,000,000 iterations; `#pragma omp atomic update` protects each increment as one indivisible update.

**Source:** [code/atomic.c](code/atomic.c)

**Compile:** `gcc -O0 -std=c11 -fopenmp code/atomic.c -o "$BIN_DIR/atomic"`

**Run:** `OMP_NUM_THREADS=4 "$BIN_DIR/atomic"`

**Expected correctness:** Actual counter equals 10,000,000.

**Screenshot:** [Execution evidence](screenshots/03_atomic_operation.png).

## Program 4 — Barrier

**Algorithm:** Four OpenMP workers print their phase-1 message, meet at a barrier, and then print their phase-2 message. The barrier ensures no phase-2 statement is reached before all phase-1 statements complete. Ordering within each phase can vary.

**Source:** [code/barrier.c](code/barrier.c)

**Compile:** `gcc -O0 -std=c11 -fopenmp code/barrier.c -o "$BIN_DIR/barrier"`

**Run:** `"$BIN_DIR/barrier"`

**Expected correctness:** All `finished phase 1` lines appear before any `started phase 2` line.

**Screenshot:** [Execution evidence](screenshots/04_barrier.png).

## Program 5 — POSIX binary semaphore

**Algorithm:** Initialize a process-local binary semaphore to 1. Two Pthreads each perform 100,000 increments; each update is between `sem_wait()` and `sem_post()`. Join both threads, destroy the semaphore, and verify the count.

**Source:** [code/semaphore.c](code/semaphore.c)

**Compile:** `gcc -O0 -std=c11 code/semaphore.c -o "$BIN_DIR/semaphore" -pthread`

**Run:** `"$BIN_DIR/semaphore"`

**Expected correctness:** Final count is 200,000.

**Screenshot:** [Execution evidence](screenshots/05_semaphore.png).

## Program 6 — Synchronization comparison

**Algorithm:** For each of 1, 2, 4, and 8 threads, run four 10,000,000-update mechanisms: unsynchronized `None`, `critical`, `atomic`, and an `omp_lock_t`. Dynamic team sizing is disabled. A team-size preflight prints requested and actual counts and terminates if they do not match. Each run is timed with `omp_get_wtime()` and emits the required columns:

```text
Mechanism | Threads | Final Count | Correctness | Time (s)
```

**Source:** [code/compare_sync.c](code/compare_sync.c)

**Compile at the same unoptimized level as specified:** `gcc -O0 -std=c11 -fopenmp code/compare_sync.c -o "$BIN_DIR/compare_sync"`

**Run:** `"$BIN_DIR/compare_sync"`

**Expected correctness:** `Critical`, `Atomic`, and `Lock` should report 10,000,000. `None` is intentionally unsynchronized: a multithreaded run can lose updates, but its exact value is not predictable.

**Screenshot:** [Execution evidence](screenshots/06_comparison_results.png).

## Compile all programs

After setting `BIN_DIR` as shown above, these commands compile all six executables outside the repository:

```bash
gcc -O0 -std=c11 -fopenmp code/race.c -o "$BIN_DIR/race"
gcc -O0 -std=c11 -fopenmp code/critical.c -o "$BIN_DIR/critical"
gcc -O0 -std=c11 -fopenmp code/atomic.c -o "$BIN_DIR/atomic"
gcc -O0 -std=c11 -fopenmp code/barrier.c -o "$BIN_DIR/barrier"
gcc -O0 -std=c11 code/semaphore.c -o "$BIN_DIR/semaphore" -pthread
gcc -O0 -std=c11 -fopenmp code/compare_sync.c -o "$BIN_DIR/compare_sync"
```



Measured on 20 December 2026 in Ubuntu/WSL using GCC, OpenMP and POSIX threads. Compilation used `-O0`. Results are transcribed from the supplied terminal screenshots, not simulated.

## Recorded correctness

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

The barrier source explicitly fixes the team at four threads. Both captures show all four finishing phase 1 before phase 2; setting OMP_NUM_THREADS=8 does not override the explicit setting. The standalone atomic eight-thread final count is not visible, but the separate comparison confirms correct atomic execution with eight threads.

## Recorded execution times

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

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [atomic.c](code/atomic.c)
- [barrier.c](code/barrier.c)
- [compare_sync.c](code/compare_sync.c)
- [critical.c](code/critical.c)
- [race.c](code/race.c)
- [semaphore.c](code/semaphore.c)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 race condition**

![01 race condition](screenshots/01_race_condition.png)

**02 critical section**

![02 critical section](screenshots/02_critical_section.png)

**03 atomic operation**

![03 atomic operation](screenshots/03_atomic_operation.png)

**04 barrier**

![04 barrier](screenshots/04_barrier.png)

**05 semaphore**

![05 semaphore](screenshots/05_semaphore.png)

**06 comparison results**

![06 comparison results](screenshots/06_comparison_results.png)


</details>

<details>
<summary>Performance visualizations</summary>

**counter correctness**

![counter correctness](graphs/counter_correctness.png)

**execution time**

![execution time](graphs/execution_time.png)


</details>
