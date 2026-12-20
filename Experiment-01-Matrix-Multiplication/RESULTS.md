# Experiment 01 — Recorded results

## CUDA validation and timings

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


![CUDA phase timing](graphs/cuda-phase-timing.png)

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


[Measurement CSV](results/measurements.csv). See [README](README.md) for original screenshots and commands.
