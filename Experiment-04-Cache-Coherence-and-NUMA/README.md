# Experiment 04 — Cache Coherence and NUMA


[← Lab overview](../README.md) | [Detailed results](RESULTS.md)

**Significance:** Explains why independent variables may still interfere through shared cache lines, and why topology matters for memory placement.

## Aim

Study MSI, MESI, and MOESI cache-coherence state behavior; demonstrate false sharing and padding; and investigate first-touch memory placement and NUMA-aware execution where real topology permits.

## Problem statement

Analyze how cache coherence protocols maintain consistent cache lines, how adjacent per-thread counters can cause false sharing, and how memory placement affects access time on NUMA systems. Use a two-core read/write simulator for MSI/MESI/MOESI, compare adjacent and padded counters, sweep a memory buffer, and combine false-sharing and memory-sweep measurements. Inspect actual NUMA topology before attempting local or remote placement. A remote-memory result must only be reported when the OS exposes a real remote node.

## Objectives

- Explain cache-line coherence and MSI, MESI, and MOESI states.
- Simulate protocol transactions for adjacent and separate cache-line layouts.
- Measure correct per-thread counter updates in adjacent and padded layouts without introducing data races.
- Measure cache-line-stride memory reads after first-touch initialization.
- Verify actual OpenMP team sizes and report correctness with every timed counter run.
- Detect exposed NUMA nodes and distinguish supported placement comparisons from unavailable remote-node tests.

## Hardware and software requirements

| Component | Configuration / requirement |
|---|---|
| Host CPU | Intel Core i5-13400; 10 physical cores, 16 logical processors |
| RAM | Approximately 32 GB |
| OS | Windows with Ubuntu WSL2 |
| C compiler/runtime | GCC 15.2.0 and OpenMP support |
| Python | Python 3 for the protocol simulator |
| NUMA inspection/binding | `lscpu`; `numactl` and `hwloc` are optional utilities and are not installed by this experiment |
| Cache-line assumption | 64 bytes; verify with `getconf LEVEL1_DCACHE_LINESIZE` and CPU information where exposed |

Previous WSL topology inspection exposed **one NUMA node (node 0, CPUs 0–15)**. WSL does not expose a distinct remote memory node in that observation. Therefore no remote-memory latency comparison can be performed on the currently observed topology. The commands below re-check the active topology; do not use a node ID unless the command reports it. The previous environment check did not find `numactl`; if it is absent, topology commands using it will report that fact. Do not install packages without approval.

## Theory

### Cache coherence

Each CPU core may hold a private cached copy of a memory line. A coherence protocol coordinates reads, writes, invalidations, and writebacks so cores do not continue using stale copies. Coherence operates on cache lines (commonly 64 bytes), not individual C variables.

### MSI, MESI, and MOESI

| State | Meaning |
|---|---|
| **M — Modified** | This cache has the dirty, authoritative copy. |
| **S — Shared** | A clean line may be present in multiple caches. |
| **I — Invalid** | This cache's copy is not valid. |
| **E — Exclusive (MESI/MOESI)** | The only clean cached copy; a later write can make it Modified without another upgrade transaction. |
| **O — Owned (MOESI)** | A dirty owner may supply data to other shared copies without immediately writing it back to memory. |

The Python program models two cores and a repeated read/write trace. It counts bus reads, read-for-ownership transactions, upgrades, invalidations, writebacks, cache-to-cache transfers, and silent E-to-M transitions. It is a teaching model, not a measurement of the Intel CPU's physical coherence protocol. The CPU's actual protocol cannot be selected by this program.

### False sharing and padding

False sharing occurs when different threads update different variables in one cache line. The variables are logically independent, so the result can remain correct, but line-level invalidations and ownership transfers can make performance worse. The adjacent layout places per-thread counters next to one another. The padded layout aligns the array to 64 bytes and spaces counters by eight 64-bit `long` values. Each thread updates only its own `volatile` counter; this prevents loop elimination while avoiding a data race in the false-sharing benchmarks.

### NUMA and first touch

NUMA systems divide memory across nodes. Access to memory attached to the executing CPU's node is local; access to another node can require an interconnect and may be slower. Linux commonly places pages on the node of the CPU that first touches them. The memory sweep initializes the buffer before timing, so that first touch follows the active process memory policy. `numactl --cpunodebind` and `--membind` can control placement only for nodes that actually exist and are available to the process.

## Inspect the real WSL topology first

Run these commands manually in Ubuntu WSL before considering any NUMA binding:

```bash
lscpu | grep -E 'Socket|Core|Thread|NUMA'
lscpu -e
getconf LEVEL1_DCACHE_LINESIZE
numactl --hardware
numactl --show
```

If `numactl` is missing, do not install it without approval. Use the available `lscpu` output and mark `numactl` binding unavailable. If only node 0 is reported, skip remote-node commands and report the local-only limitation. A VM-created pair of virtual nodes on one physical socket would not establish a genuine remote physical-memory comparison.

## Build setup

From Ubuntu WSL, keep all executables outside the repository:

```bash
# From the lab root (adjust the path to your extracted folder):
cd Experiment-04-Cache-Coherence-and-NUMA
export BIN_DIR=/tmp/cache-coherence-numa-exp04
mkdir -p "$BIN_DIR"
```

## Program 1 — MSI/MESI/MOESI protocol simulator

**Algorithm:** For each protocol and each layout, simulate core 0 reading/writing x and core 1 reading/writing y. Adjacent maps both counters to cache line A; padded maps x and y to distinct lines A and B. Print an initial two-iteration state trace and transaction totals for the requested number of iterations.

**Source:** [code/coherence_sim.py](code/coherence_sim.py)

**Run:** `python3 code/coherence_sim.py 1000`

**Expected observation:** Protocol states and transaction counts differ by policy and layout. These are simulator counters, not hardware performance times.

**Screenshot:** [Execution evidence](screenshots/02-coherence-protocol-simulation.png).

## Program 2 — Adjacent versus padded counters

**Algorithm:** Run 100,000,000 total increments with the requested OpenMP team, once with adjacent counters and once with 64-byte-spaced counters. The program verifies the actual team size, checks the total, and times only the worker region with `omp_get_wtime()`.

**Source:** [code/false_sharing.c](code/false_sharing.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/false_sharing.c -o "$BIN_DIR/false_sharing"`

**Run (example with two threads; recorded standalone runs used 4 and 8):**

```bash
OMP_NUM_THREADS=2 "$BIN_DIR/false_sharing" adjacent
OMP_NUM_THREADS=2 "$BIN_DIR/false_sharing" padded
```

For future repeatability, repeat each layout three times and compare medians. Also try supported counts such as 1, 2, and 4. Both layouts should total 100,000,000. A performance difference is an expected observation, not a guaranteed result.

**Screenshot:** [Execution evidence](screenshots/03-false-sharing-adjacent-padded.png).

## Program 3 — NUMA memory sweep

**Algorithm:** Allocate a 512 MB aligned byte buffer and initialize it before the timer (first touch). For four passes, read one byte every 64 bytes using an OpenMP reduction. Validate the checksum and report the actual requested team size and elapsed time.

**Source:** [code/numa_sweep.c](code/numa_sweep.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/numa_sweep.c -o "$BIN_DIR/numa_sweep"`

**Default first-touch run:** `OMP_NUM_THREADS=2 "$BIN_DIR/numa_sweep" 512`

**Local binding, only when node 0 is reported and `numactl` is available:**

```bash
numactl --cpunodebind=0 --membind=0 env OMP_NUM_THREADS=2 "$BIN_DIR/numa_sweep" 512
```

**Remote binding:** Use `--cpunodebind=0 --membind=1` only if `numactl --hardware` reports node 1 and WSL allows binding to it. With the previously observed one-node topology, this comparison is unavailable; no remote timing is claimed.

**Expected correctness:** With a 512 MiB buffer, 64-byte stride, four passes, and each sampled byte initialized to 1, the checksum is 33,554,432. This value is a correctness expectation, not a performance measurement.

**Screenshot:** [Execution evidence](screenshots/04-numa-topology-and-memory-sweep.png).

## Program 4 — Combined false-sharing and NUMA comparison

**Algorithm:** Compare adjacent and padded per-thread counters for 1, 2, and 4 threads, with 100,000,000 total updates per case. Then first-touch a 512 MB buffer and time four cache-line-stride read passes at 1 and 2 threads. Counter totals and memory checksum are validated. The output separates counter-layout results from memory-sweep results.

**Source:** [code/compare_numa.c](code/compare_numa.c)

**Compile:** `gcc -O2 -std=c11 -fopenmp code/compare_numa.c -o "$BIN_DIR/compare_numa"`

**Default placement:** `"$BIN_DIR/compare_numa"`

**Local node binding, only when supported:** `numactl --cpunodebind=0 --membind=0 "$BIN_DIR/compare_numa"`

**Remote node binding:** `numactl --cpunodebind=0 --membind=1 "$BIN_DIR/compare_numa"` only if a real node 1 is reported. Skip this on the previously observed single-node WSL view.

**Expected correctness:** Every counter total is 100,000,000. The four-pass memory checksum is 33,554,432. Measured times are summarized below.

**Screenshot:** [Execution evidence](screenshots/05-combined-comparison-default.png).

**CPU-affinity evidence:** [Node 0 CPU affinity](screenshots/06-combined-comparison-node0-cpu-affinity.png). With this single-node configuration, the actual command is `taskset -c 0-15 "$BIN_DIR/compare_numa"`; it does not bind memory.

## Compile all C programs

```bash
gcc -O2 -std=c11 -fopenmp code/false_sharing.c -o "$BIN_DIR/false_sharing"
gcc -O2 -std=c11 -fopenmp code/numa_sweep.c -o "$BIN_DIR/numa_sweep"
gcc -O2 -std=c11 -fopenmp code/compare_numa.c -o "$BIN_DIR/compare_numa"
```



## Environment
Intel Core i5-13400; WSL reports 16 logical CPUs, 8 cores per socket, one socket and one NUMA node (0, CPUs 0–15). GCC 15.2.0; Python 3.14.4. Reported caches: L1d 384 KiB, L1i 256 KiB, L2 10 MiB, L3 20 MiB. numactl unavailable.

## Protocol simulation
Two logical cores, 1,000 iterations per layout. Simulated bus totals for adjacent/padded: MSI 4000/4, MESI 3999/2, MOESI 3999/2. Padding reduces modeled coherence traffic. These are simulator counts, not hardware counters or timings. See [CSV](results/protocol_simulation.csv) and [graph](graphs/protocol_simulation.png).

## False sharing
All displayed runs produced 100,000,000 increments correctly. Speedup = adjacent time / padded time. Times are individual observations, not averages.

| Run | Threads | Adjacent (s) | Padded (s) | Speedup |
|---|---:|---:|---:|---:|
| standalone | 4 | 0.007182 | 0.006143 | 1.169x |
| standalone | 8 | 0.009905 | 0.006199 | 1.598x |
| default | 1 | 0.022081 | 0.021998 | 1.004x |
| default | 2 | 0.013404 | 0.011193 | 1.198x |
| default | 4 | 0.013229 | 0.005654 | 2.340x |
| node0_cpu_affinity | 1 | 0.020486 | 0.021016 | 0.975x |
| node0_cpu_affinity | 2 | 0.014140 | 0.012066 | 1.172x |
| node0_cpu_affinity | 4 | 0.006442 | 0.005753 | 1.120x |

Padding improved the standalone 4- and 8-thread runs; the affinity one-thread run was slightly slower with padding. Timing variation and scheduling can affect the comparison. See [CSV](results/false_sharing.csv) and graphs in `graphs/`.

## First-touch memory sweep
512 MB, 64-byte stride (standalone), four passes. All visible sums equal 33,554,432.

| Run | Threads | Repeat | Time (s) |
|---|---:|---:|---:|
| standalone | 16 | 1 | 0.115324 |
| standalone | 16 | 2 | 0.118358 |
| standalone | 16 | 3 | Not visible |
| default | 1 | 1 | 0.15308 |
| default | 2 | 1 | 0.121513 |
| node0_cpu_affinity | 1 | 1 | 0.193897 |
| node0_cpu_affinity | 2 | 1 | 0.125458 |

Mean of two visible standalone timings: 0.116841 s. The third standalone timing is not visible and is excluded. The combined program prints memory-sweep rows at 1 and 2 threads; both are visible. See [CSV](results/memory_sweep.csv) and [graph](graphs/memory_sweep.png).

## Evidence and limitations
All six evidence categories are included, with a separate tool-availability capture. Images were recropped from original terminal screenshots to preserve visible rows and recorded commands. Node 0 CPU affinity was requested using taskset -c 0-15; this is not explicit memory binding and covers all exposed CPUs. No remote NUMA node exists in the observed environment. No remote-memory latency or NUMA placement advantage can be inferred. The affinity filename differs from the original local-memory-binding checklist to reflect what was actually executed.

## Conclusion
The protocol simulation illustrates reduced coherence transactions with padding. Real execution results demonstrate correct counters and lower padded times in most multi-thread comparisons. The first-touch sweep validates memory access on the available single-node WSL topology; multi-node NUMA effects remain untested.

## Source and execution evidence

[All source files](code/) · [Detailed observations and results](RESULTS.md) · [Measurement data](results/) · [Graphs](graphs/)

<details>
<summary>Program files</summary>

- [coherence_sim.py](code/coherence_sim.py)
- [compare_numa.c](code/compare_numa.c)
- [false_sharing.c](code/false_sharing.c)
- [numa_sweep.c](code/numa_sweep.c)

</details>

<details>
<summary>Execution screenshots (in order)</summary>

**01 environment and topology**

![01 environment and topology](screenshots/01-environment-and-topology.png)

**01a numa tool availability**

![01a numa tool availability](screenshots/01a-numa-tool-availability.png)

**02 coherence protocol simulation**

![02 coherence protocol simulation](screenshots/02-coherence-protocol-simulation.png)

**03 false sharing adjacent padded**

![03 false sharing adjacent padded](screenshots/03-false-sharing-adjacent-padded.png)

**04 numa topology and memory sweep**

![04 numa topology and memory sweep](screenshots/04-numa-topology-and-memory-sweep.png)

**05 combined comparison default**

![05 combined comparison default](screenshots/05-combined-comparison-default.png)

**06 combined comparison node0 cpu affinity**

![06 combined comparison node0 cpu affinity](screenshots/06-combined-comparison-node0-cpu-affinity.png)


</details>

<details>
<summary>Performance visualizations</summary>

**false sharing default**

![false sharing default](graphs/false_sharing_default.png)

**false sharing node0 cpu affinity**

![false sharing node0 cpu affinity](graphs/false_sharing_node0_cpu_affinity.png)

**false sharing standalone**

![false sharing standalone](graphs/false_sharing_standalone.png)

**memory sweep**

![memory sweep](graphs/memory_sweep.png)

**protocol simulation**

![protocol simulation](graphs/protocol_simulation.png)


</details>
