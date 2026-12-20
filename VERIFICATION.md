# Final repository verification

[Return to lab overview](README.md)

Reviewed the uploaded final archive against the eight experiment folders, the supplied standard reference ZIP, existing lab instructions and the student's recorded evidence. This is a packaging and source-readiness audit, not a new benchmark campaign.

## Inventory

| Experiment | Source programs | Screenshots | Graphs | Measurement CSVs |
|---|---:|---:|---:|---:|
| 01 — Matrix multiplication | 5 | 17 | 1 | 1 |
| 02 — Multithreading | 13 | 13 | 3 | 1 |
| 03 — Synchronization | 6 | 6 | 2 | 1 |
| 04 — Cache coherence and NUMA | 4 | 7 | 5 | 3 |
| 05 — Neural network layers | 1 | 5 | 2 | 2 |
| 06 — CUDA memory optimization | 1 | 10 | 3 | 1 |
| 07 — Profiling and utilization | 2 | 27 | 5 | 2 |
| 08 — Mixed precision | 12 | 13 | 2 | 2 |
| **Total** | **44** | **98** | **23** | **13** |

Experiment 01 also includes an MPI hostfile example. Each experiment has a README and RESULTS file. The standard archive's named Experiment 02–07 programs are represented, and the five Experiment 01 source programs and twelve Experiment 08 Python files are included.

## Source and evidence audit

- All 26 C files, 3 CUDA files, and 15 Python files are present. **24 non-MPI C files compiled successfully** with GCC. Two MPI sources could not be compiled in the audit environment because the MPI development headers were absent. Both remain included.
- All 15 Python files passed syntax checks, including the corrected Experiment 08 helpers.
- CUDA compiler/runtime hardware was not available in the final audit environment. The original native Windows CUDA executions and profiling/training evidence are retained; no new GPU benchmark is claimed.
- Two reproducibility errors were corrected in Experiment 08: the MNIST helper previously selected CIFAR-10 and wrote the CIFAR-10 CSV; the CIFAR-10 helper previously wrote results.csv instead of results_cifar10.csv. These corrected files have not been retrained on the GPU. All other source contents were preserved; Experiment 08 code and generated artifacts were moved to their respective folders.
- Earlier stale “pending” sections were replaced with observations, results and limitations. A single overall README and a uniform experiment structure were added.
- Experiment 03–06 screenshot crops were corrected using the student's original screenshots, removing surrounding browser chrome and preserving available commands and result rows. No missing terminal text was recreated. Experiment 04 has a separate crop documenting numactl unavailability. Multiple crops of one execution are not counted as independent runs.

## Evidence limitations and scientific interpretation

| Experiment | Qualification |
|---|---|
| 01 | Earlier sequential/OpenMP/MPI captures document historical runs, not an equal-precision or same-hardware benchmark of the repackaged implementations. |
| 02 | Final explicit PASS lines for sequential repetition 5 and the two 16-thread cases are not visible; the displayed errors are zero within tolerance. |
| 03 | Standalone eight-thread atomic final count is missing; full synchronized comparison confirms eight-thread correctness. Barrier is fixed to four threads in the source. |
| 04 | MSI/MESI/MOESI results are simulated. Single exposed NUMA node and absent numactl mean remote-memory tests are not possible. CPU affinity is not memory binding. Third standalone sweep time is not visible. |
| 05 | Timings are reported averages; individual samples are not supplied. Forward pass is inference, not training. |
| 06 | Transpose is fully checked; naive matmul checks 20 CPU-reference samples, not every element. |
| 07 | Terminal profiler summaries and trace analysis are supplied, but not raw JSON traces, full utilization CSVs, binary profiler reports, or GUI timeline captures. No average sampled GPU utilization is fabricated. NCU counters describe one selected launch. |
| 08 | Results and charts are original; batch 256 is only the largest tested batch. Earlier MNIST captures support dataset activity, but the uploaded helper contained configuration errors that are now corrected; fresh GPU training was not performed. |

The repository is organized for upload; the evidence limitations above remain visible rather than being concealed or filled with invented data. No Git push was performed by this audit.

## Archive integrity

All 98 screenshot files and 23 chart images decoded successfully; all 13 CSVs passed field-count checks; all relative Markdown links resolved. The original sources were byte-compared: only the two documented Experiment 08 helpers differ.
