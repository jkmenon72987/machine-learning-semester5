"""
Lab 9 - Task 4: CPU thread scaling.

Thread counts [1, 2, 4, 8, max]. "max" = logical CPUs detected at run time
(8 on this Ryzen 5 7520U), which equals 8, so it is measured once and labelled
"8 (max)" instead of being duplicated.

For each thread count and each workload (batch 1 = single-sample latency,
batch 64 = batched inference): 10 warm-up + 100 timed forward passes.
    speedup    = T_median(1 thread) / T_median(n threads)
    ideal      = n
    efficiency = speedup / n
torch.set_num_threads controls PyTorch's intra-op (OpenMP) pool; the original
setting is restored afterwards (checked).

Outputs:
    results/thread_scaling_results.csv
    results/thread_scaling_summary.json
"""

import os

import torch

from common import (CONFIG, RunMonitor, benchmark_images, load_model, percentile_summary, preflight,
                    run_protocol, save_csv, save_json, set_seed, torch_threads)


def thread_counts():
    detected = os.cpu_count()
    counts = list(CONFIG["threads"]["counts"])
    duplicate = detected in counts
    if not duplicate:
        counts.append(detected)
    return sorted(set(counts)), detected, duplicate


def main():
    set_seed()
    conditions = preflight("task4_threads")
    original_threads = torch.get_num_threads()
    counts, max_threads, duplicate = thread_counts()
    print(f"Thread counts: {counts} (max detected = {max_threads}; duplicate of listed value: {duplicate})")

    model = load_model()
    batch_sizes = CONFIG["threads"]["batch_sizes"]
    images, _ = benchmark_images(max(batch_sizes))

    rows = []
    monitor = RunMonitor("task4_threads").__enter__()
    with torch.inference_mode():
        for batch_size in batch_sizes:
            batch = images[:batch_size].contiguous()
            baseline = None
            for count in counts:
                monitor.mark(f"b{batch_size}_t{count}")
                with torch_threads(count):
                    assert torch.get_num_threads() == count
                    _, measured = run_protocol(model, [batch])
                stats = percentile_summary(measured)
                baseline = baseline or stats["p50_ms"]
                speedup = baseline / stats["p50_ms"]
                rows.append({
                    "batch_size": batch_size,
                    "threads": count,
                    "label": f"{count} (max)" if count == max_threads else str(count),
                    "p50_ms": stats["p50_ms"], "p95_ms": stats["p95_ms"], "p99_ms": stats["p99_ms"],
                    "mean_ms": stats["mean_ms"],
                    "throughput_images_per_s": batch_size * len(measured) / (sum(measured) / 1000),
                    "speedup": speedup,
                    "ideal_speedup": count,
                    "parallel_efficiency": speedup / count,
                })
                print(f"batch {batch_size:3d} threads {count}: p50 {stats['p50_ms']:.3f} ms  "
                      f"speedup {speedup:.2f}x (ideal {count}x)  efficiency {speedup / count:.0%}")

    restored = torch.get_num_threads()
    monitor.__exit__(None, None, None)
    clocks = monitor.segment_clocks()
    for row in rows:
        row["effective_clock_mhz"] = clocks.get(f"b{row['batch_size']}_t{row['threads']}")
    save_csv(rows, "thread_scaling_results.csv")
    save_json({
        "task": "Task 4 - CPU thread scaling",
        "thread_counts_requested": CONFIG["threads"]["counts"] + ["max"],
        "max_threads_detected": max_threads,
        "physical_cores": CONFIG["peak_performance"]["cores"],
        "max_duplicates_listed_value": duplicate,
        "note": ("max = 8 logical CPUs equals the listed value 8, so it was measured once "
                 "and labelled '8 (max)'" if duplicate else "max measured separately"),
        "thread_control": "torch.set_num_threads (intra-op OpenMP pool), restored after use",
        "speedup_formula": "median latency with 1 thread / median latency with n threads",
        "original_threads": original_threads,
        "threads_after_experiment": restored,
        "threads_restored": restored == original_threads,
        "results": rows,
        "preflight": conditions,
        "monitor": monitor.summary(),
    }, "thread_scaling_summary.json")
    print(f"Threads restored to {restored} (original {original_threads})")


if __name__ == "__main__":
    main()
