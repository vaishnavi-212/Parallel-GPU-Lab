# Experiment 05 — Neural Network Layers in CUDA: Results

## Environment
NVIDIA GeForce RTX 5060 Ti; driver 621.24; CUDA Toolkit 13.5.37; Visual Studio 2026 x64 compiler environment. Native Windows execution.

## Workload and validation
Two dense layers with bias, ReLU and stable sigmoid. Batch 256, input 128, hidden 64, output 10. Matrix block 16×16; layer 1 grid 4×16; layer 2 grid 1×16; activation block 256 threads. Matrix+bias known answer (23, 27, 50, 63), ReLU, sigmoid and full forward pass all PASS. Maximum absolute error displayed 0.000000 (tolerance < 0.000100); displayed precision does not establish exact equality.

## Measured average times
| Metric | ms |
|---|---:|
| CPU forward | 0.992305 |
| GPU kernels | 0.027797 |
| Host to device | 0.072805 |
| Device to host | 0.042235 |
| GPU end-to-end | 0.146370 |

Reported CPU/kernel speedup: 35.698535×. Reported CPU/end-to-end speedup: 6.779429×. Speedup = CPU time / GPU time. End-to-end time reduction approximately 85.25%. Transfer times total 0.115040 ms; separately reported components need not sum exactly to end-to-end timing. Transfer overhead substantially reduces the kernel-only advantage.

## Evidence
- [01-cuda-environment.png](screenshots/01-cuda-environment.png)
- [02-compilation-success.png](screenshots/02-compilation-success.png)
- [03-kernel-validation.png](screenshots/03-kernel-validation.png)
- [04-forward-pass-results.png](screenshots/04-forward-pass-results.png)
- [05-performance-breakdown.png](screenshots/05-performance-breakdown.png)

The five images are crops of two actual terminal captures; forward-pass and timing evidence overlap intentionally. The environment crop omits the mistyped compiler lookup; the compilation crop shows the corrected x64 compiler lookup and generated executable. No new runs or fabricated outputs were added. Timing averages are as printed; individual samples and repetition count are not visible, so variability cannot be assessed.

## Graphs and data
- [CPU/GPU comparison](graphs/cpu_gpu_comparison.png)
- [GPU timing breakdown](graphs/gpu_timing_breakdown.png)
- [Timings CSV](results/timings.csv)
- [Validation CSV](results/validation.csv)

## Conclusion
The CUDA implementation successfully executed the two-layer forward pass on the RTX 5060 Ti and matched the CPU reference within the stated tolerance. GPU acceleration improved both kernel-only and end-to-end time for this workload. These results demonstrate inference operations, not model training, and do not establish speedups for other network sizes.
