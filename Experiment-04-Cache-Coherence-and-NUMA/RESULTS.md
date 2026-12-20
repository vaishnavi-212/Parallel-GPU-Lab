# Experiment 04 — Cache Coherence and NUMA: Results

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
