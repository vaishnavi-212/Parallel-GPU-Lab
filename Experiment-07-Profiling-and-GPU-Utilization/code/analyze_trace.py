"""Summarize GPU kernels, copies, overlap, and kernel-idle gaps in PyTorch traces.

The utilization computed here is a trace-window estimate (union of kernel
intervals / observed GPU activity window), not a hardware utilization counter.
Use nvidia-smi sampling for the separate device-level utilization series.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Iterable

GAP_US = 50.0
COMPUTE_NAME_HINTS = ("gemm", "sgemm", "cutlass", "cublas", "wmma")


def merge(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def duration(intervals: Iterable[tuple[float, float]]) -> float:
    return sum(end - start for start, end in intervals)


def overlap(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> float:
    i = j = shared = 0
    while i < len(first) and j < len(second):
        left = max(first[i][0], second[j][0])
        right = min(first[i][1], second[j][1])
        if right > left:
            shared += right - left
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return shared


def event_intervals(events: list[dict], accepted_categories: tuple[str, ...]) -> list[tuple[float, float]]:
    result = []
    for event in events:
        if event.get("ph") != "X" or event.get("cat", "") not in accepted_categories:
            continue
        start = float(event.get("ts", 0.0))
        end = start + float(event.get("dur", 0.0))
        if end > start:
            result.append((start, end))
    return result


def analyze(path: Path) -> tuple[float, float, float, float, int] | None:
    with path.open(encoding="utf-8") as file:
        raw = json.load(file)
    events = raw.get("traceEvents", []) if isinstance(raw, dict) else raw
    kernels = event_intervals(events, ("kernel",))
    copies = event_intervals(events, ("gpu_memcpy", "gpu_memset"))
    if not kernels:
        print(f"{path}: no GPU kernel events found; check trace support and profiler compatibility")
        return None

    merged_kernels = merge(kernels)
    merged_copies = merge(copies)
    all_events = merge(merged_kernels + merged_copies)
    span = all_events[-1][1] - all_events[0][0]
    busy = duration(merged_kernels)
    copy_busy = duration(merged_copies)
    copy_overlap = overlap(merged_kernels, merged_copies)
    gaps = [merged_kernels[i + 1][0] - merged_kernels[i][1]
            for i in range(len(merged_kernels) - 1)]
    large_gaps = [gap for gap in gaps if gap > GAP_US]

    kernel_summary: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0])
    copy_summary: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0])
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat", "")
        name = str(event.get("name", "unknown"))[:80]
        event_duration = float(event.get("dur", 0.0))
        target = kernel_summary if category == "kernel" else copy_summary if category in ("gpu_memcpy", "gpu_memset") else None
        if target is not None:
            target[name][0] += 1
            target[name][1] += event_duration

    trace_util = 100.0 * busy / span if span > 0 else 0.0
    print(f"\nTrace: {path}")
    print(f"Observed GPU activity window             : {span / 1000.0:.3f} ms")
    print(f"Union of kernel-active intervals         : {busy / 1000.0:.3f} ms")
    print(f"Trace-derived kernel busy/window estimate: {trace_util:.2f}% (not nvidia-smi utilization)")
    print(f"Union of copy intervals                  : {copy_busy / 1000.0:.3f} ms")
    print(f"Copy/kernel overlap                      : {copy_overlap / 1000.0:.3f} ms")
    print(f"Kernel gaps > {GAP_US:.0f} us                    : {len(large_gaps)}; {sum(large_gaps) / 1000.0:.3f} ms total")
    print("\nKernel events (name-based bound label is only a hint):")
    for name, (calls, total_us) in sorted(kernel_summary.items(), key=lambda row: -row[1][1]):
        hint = "compute-bound hint" if any(word in name.lower() for word in COMPUTE_NAME_HINTS) else "unclassified/name hint"
        print(f"  {int(calls):6d} calls  {total_us / 1000.0:10.3f} ms  {hint:24s} {name}")
    print("Copy events:")
    for name, (calls, total_us) in sorted(copy_summary.items(), key=lambda row: -row[1][1]):
        print(f"  {int(calls):6d} calls  {total_us / 1000.0:10.3f} ms  {name}")
    return span, busy, copy_busy, copy_overlap, len(large_gaps)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    results = [(path, analyze(path)) for path in args.traces]
    valid = [(path, result) for path, result in results if result is not None]
    if len(valid) > 1:
        print("\nTrace comparison (record measured end-to-end time separately from trace window):")
        print(f"{'Trace':<28}{'Busy/window %':>16}{'Overlap ms':>14}{'Gaps >50us':>14}")
        for path, (span, busy, _, copy_overlap, gap_count) in valid:
            busy_pct = 100.0 * busy / span if span > 0 else 0.0
            print(f"{str(path):<28}{busy_pct:16.2f}{copy_overlap / 1000.0:14.3f}{gap_count:14d}")


if __name__ == "__main__":
    main()
