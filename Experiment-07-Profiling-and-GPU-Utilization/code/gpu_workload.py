"""Experiment 07: profile a pageable baseline and pinned/streamed pipeline.

Both modes use identical deterministic batches and weights. This is an
inference-style workload used to study transfers, kernels, and overlap; it is
not a training workload.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

try:
    import torch
except ImportError as exc:
    raise SystemExit("PyTorch is required; no installation was attempted.") from exc


def make_weights(cols: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(1)
    return (torch.randn(cols, cols, generator=generator) / math.sqrt(cols)).to("cuda")


def make_host_batches(rows: int, cols: int, pinned: bool, unique: int = 4) -> list[torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(0)
    batches = []
    for _ in range(unique):
        batch = torch.randn(rows, cols, generator=generator)
        batches.append(batch.pin_memory() if pinned else batch)
    return batches


def compute(batch: torch.Tensor, weights: torch.Tensor, reps: int) -> torch.Tensor:
    result = batch
    for _ in range(reps):
        result = result @ weights
        result = torch.relu(result)
        result = result.mul(0.5).add(1.0)
    return result.sum(dim=1)


def run_baseline(host: list[torch.Tensor], weights: torch.Tensor,
                 reps: int, batches: int) -> torch.Tensor:
    results = []
    for index in range(batches):
        batch = host[index % len(host)].to("cuda")
        result = compute(batch, weights, reps)
        results.append(result.to("cpu"))
    torch.cuda.synchronize()
    return torch.stack(results)


def run_optimized(host: list[torch.Tensor], weights: torch.Tensor,
                  reps: int, batches: int) -> torch.Tensor:
    rows, cols = host[0].shape
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()
    buffers = [torch.empty((rows, cols), device="cuda") for _ in range(2)]
    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]
    output_host = torch.empty((batches, rows), pin_memory=True)

    torch.cuda.synchronize()
    for event in freed:
        event.record(compute_stream)

    def issue_copy(batch_index: int) -> None:
        slot = batch_index % 2
        copy_stream.wait_event(freed[slot])
        with torch.cuda.stream(copy_stream):
            buffers[slot].copy_(host[batch_index % len(host)], non_blocking=True)
            copied[slot].record(copy_stream)

    issue_copy(0)
    for index in range(batches):
        slot = index % 2
        if index + 1 < batches:
            issue_copy(index + 1)
        compute_stream.wait_event(copied[slot])
        with torch.cuda.stream(compute_stream):
            result = compute(buffers[slot], weights, reps)
            freed[slot].record(compute_stream)
            output_host[index].copy_(result, non_blocking=True)

    torch.cuda.synchronize()
    return output_host


def execute(mode: str, host: list[torch.Tensor], weights: torch.Tensor,
            reps: int, batches: int) -> torch.Tensor:
    if mode == "baseline":
        return run_baseline(host, weights, reps, batches)
    return run_optimized(host, weights, reps, batches)


def timed_run(mode: str, host: list[torch.Tensor], weights: torch.Tensor,
              reps: int, batches: int) -> tuple[torch.Tensor, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    output = execute(mode, host, weights, reps, batches)
    torch.cuda.synchronize()
    return output, time.perf_counter() - start


def describe_result(mode: str, result: torch.Tensor, elapsed: float, batches: int) -> None:
    checksum = result.double().sum().item()
    print(f"Mode             : {mode}")
    print(f"Batches          : {batches}")
    print(f"Total time       : {elapsed:.6f} s")
    print(f"Time per batch   : {elapsed / batches * 1000.0:.6f} ms")
    print(f"Throughput       : {batches / elapsed:.6f} batches/s")
    print(f"Checksum         : {checksum:.12e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("baseline", "optimized", "compare"), required=True)
    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)
    parser.add_argument("--output-dir", default=os.path.join(os.environ.get("TEMP", "."), "parallel-lab-exp07"))
    args = parser.parse_args()

    if min(args.batches, args.rows, args.cols, args.reps, args.profile_batches) <= 0:
        parser.error("batch, dimension, repetition, and profile-batch values must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this PyTorch installation. A CUDA-enabled PyTorch build is required.")

    print(f"GPU              : {torch.cuda.get_device_name(0)}")
    print(f"PyTorch          : {torch.__version__}")
    print(f"CUDA build       : {torch.version.cuda}")
    print(f"Batch shape      : {args.rows} x {args.cols} ({args.rows * args.cols * 4 / 1e6:.3f} MB, float32)")
    print(f"GEMM repetitions : {args.reps}")

    modes = ("baseline", "optimized") if args.mode == "compare" else (args.mode,)
    results: dict[str, tuple[torch.Tensor, float]] = {}
    host_by_mode: dict[str, list[torch.Tensor]] = {}
    weights = make_weights(args.cols)

    for mode in modes:
        host = make_host_batches(args.rows, args.cols, pinned=(mode == "optimized"))
        host_by_mode[mode] = host
        execute(mode, host, weights, args.reps, min(3, args.batches))  # warm-up
        torch.cuda.synchronize()
        results[mode] = timed_run(mode, host, weights, args.reps, args.batches)
        print()
        describe_result(mode, results[mode][0], results[mode][1], args.batches)

    if args.mode == "compare":
        baseline = results["baseline"][0]
        optimized = results["optimized"][0]
        max_abs_error = (baseline - optimized).abs().max().item()
        same = torch.allclose(baseline, optimized, rtol=1.0e-5, atol=1.0e-6)
        speedup = results["baseline"][1] / results["optimized"][1]
        print(f"\nBaseline/optimized maximum absolute error: {max_abs_error:.9e}")
        print(f"Numerical comparison (rtol=1e-5, atol=1e-6): {'PASS' if same else 'FAIL'}")
        print(f"End-to-end speedup (baseline/optimized): {speedup:.6f}x")
        if not same:
            raise SystemExit("Baseline and optimized numerical outputs differ beyond tolerance.")

    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        for mode in modes:
            host = host_by_mode[mode]
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as profiler:
                execute(mode, host, weights, args.reps, min(args.profile_batches, args.batches))
                torch.cuda.synchronize()
            trace_path = output_dir / f"trace_{mode}.json"
            profiler.export_chrome_trace(str(trace_path))
            print(f"\nTrace saved     : {trace_path}")
            print(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=15))


if __name__ == "__main__":
    main()
