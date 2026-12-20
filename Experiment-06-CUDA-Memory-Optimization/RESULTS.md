# Experiment 06 — Measured results

RTX 5060 Ti, CUDA 13.5.37, driver 621.24, compute capability 12.0. Windows Developer Command Prompt.

Three default runs (transpose 4096, matmul 1024), one smaller run and one edge-dimension run. All transpose checks passed with zero maximum error; matrix multiplication passed 20 CPU-reference samples per run (not exhaustive validation).

## Default averages

- Uncoalesced: 0.794950 ms, 168.838 GB/s.
- Coalesced: 0.420411 ms, 319.254 GB/s.
- Mean reported speedup: 1.891x; time reduction 47.11%.
- Naive matmul: 1.371236 ms, 1566.094 GFLOPS.

## Evidence and analysis

[Raw measured results](results/benchmarks.csv) include transfer timings. Effective transpose bandwidth is 2*N*N*4 bytes divided by kernel time. Shared-memory coalescing improves effective bandwidth; smaller matrices may benefit from caching, so effective bandwidth is not a direct measurement of DRAM bandwidth. Transfer times are separate from kernel times. Naive matmul is a baseline only.

![Transpose timing](graphs/transpose_time.png)

![Bandwidth](graphs/transpose_bandwidth.png)

![Matmul throughput](graphs/matmul_throughput.png)

## Conclusion

Coalesced transpose reduced kernel time in every measured run, preserving exact transpose correctness. Non-aligned sizes passed the reported checks. No optimized matmul comparison was performed.

## Screenshots

Ten crops from five original terminal captures; some crops share a run, not independent measurements.
- [01-gpu-configuration](screenshots/01-gpu-configuration.png)
- [02-cuda-compiler-configuration](screenshots/02-cuda-compiler-configuration.png)
- [03-cuda-compilation-success](screenshots/03-cuda-compilation-success.png)
- [04-transpose-kernel-results](screenshots/04-transpose-kernel-results.png)
- [05-matmul-results](screenshots/05-matmul-results.png)
- [06-default-run-1](screenshots/06-default-run-1.png)
- [07-default-run-2](screenshots/07-default-run-2.png)
- [08-default-run-3](screenshots/08-default-run-3.png)
- [09-smaller-matrix-benchmark](screenshots/09-smaller-matrix-benchmark.png)
- [10-edge-dimension-validation](screenshots/10-edge-dimension-validation.png)
