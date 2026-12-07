"""
Lab 9 - Task 3: Throughput versus batch size.

Batch sizes [1, 2, 4, 8, 16, 32, 64, 128]; for each: 10 warm-up + 100 timed
forward passes on the same seed-42 test images, 4 threads.
    throughput = batch_size * repetitions / total timed inference time
The whole sweep is repeated 3 times (independent trials) to show variation.
"Stops improving": the first batch size after which the next size raises the
mean throughput by less than 10 %.

Outputs:
    results/throughput_results.csv        one row per trial and batch size
    results/throughput_summary.json       per-batch-size means + plateau
"""

import statistics

import torch

from common import (CONFIG, PROTOCOL, RunMonitor, benchmark_images, load_model, percentile_summary,
                    preflight, run_protocol, save_csv, save_json, set_protocol_threads,
                    set_seed)


def find_plateau(batch_sizes, throughputs, threshold):
    """First batch size b_i such that throughput(b_{i+1}) / throughput(b_i) - 1 < threshold."""
    for i in range(len(batch_sizes) - 1):
        gain = throughputs[i + 1] / throughputs[i] - 1
        if gain < threshold:
            return batch_sizes[i], gain
    return batch_sizes[-1], None


def main():
    set_seed()
    conditions = preflight("task3_throughput")
    set_protocol_threads()
    settings = CONFIG["throughput"]
    batch_sizes = settings["batch_sizes"]
    model = load_model()
    images, _ = benchmark_images(max(batch_sizes))

    rows = []
    monitor = RunMonitor("task3_throughput").__enter__()
    with torch.inference_mode():
        for trial in range(1, settings["trials"] + 1):
            for batch_size in batch_sizes:
                batch = images[:batch_size].contiguous()
                monitor.mark(f"t{trial}_b{batch_size}")
                _, measured = run_protocol(model, [batch])
                stats = percentile_summary(measured)
                total_s = sum(measured) / 1000
                rows.append({
                    "trial": trial, "batch_size": batch_size, "threads": torch.get_num_threads(),
                    "repetitions": len(measured),
                    "batch_latency_p50_ms": stats["p50_ms"], "batch_latency_p95_ms": stats["p95_ms"],
                    "batch_latency_p99_ms": stats["p99_ms"], "batch_latency_mean_ms": stats["mean_ms"],
                    "latency_per_image_ms": stats["mean_ms"] / batch_size,
                    "total_time_s": total_s,
                    "throughput_images_per_s": batch_size * len(measured) / total_s,
                })
                print(f"trial {trial} batch {batch_size:4d}: {rows[-1]['throughput_images_per_s']:8.1f} img/s "
                      f"(p50 {stats['p50_ms']:.3f} ms per batch)")
    monitor.__exit__(None, None, None)
    clocks = monitor.segment_clocks()
    for row in rows:  # mean effective clock while this configuration was measured
        row["effective_clock_mhz"] = clocks.get(f"t{row['trial']}_b{row['batch_size']}")
    save_csv(rows, "throughput_results.csv")

    summary_rows = []
    for batch_size in batch_sizes:
        values = [r["throughput_images_per_s"] for r in rows if r["batch_size"] == batch_size]
        p50s = [r["batch_latency_p50_ms"] for r in rows if r["batch_size"] == batch_size]
        summary_rows.append({
            "batch_size": batch_size,
            "throughput_mean": statistics.mean(values),
            "throughput_std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "throughput_min": min(values), "throughput_max": max(values),
            "batch_latency_p50_ms_mean": statistics.mean(p50s),
        })
    means = [r["throughput_mean"] for r in summary_rows]
    plateau, gain = find_plateau(batch_sizes, means, settings["plateau_threshold"])
    best = max(summary_rows, key=lambda r: r["throughput_mean"])
    save_json({
        "task": "Task 3 - throughput vs batch size",
        "formula": "throughput = batch_size * repetitions / total timed inference time",
        "threads": PROTOCOL["default_threads"],
        "warmup_iterations": PROTOCOL["warmup_iterations"],
        "repetitions": PROTOCOL["repetitions"],
        "trials": settings["trials"],
        "per_batch_size": summary_rows,
        "plateau_rule": f"first batch size where doubling it gains < {settings['plateau_threshold']:.0%} throughput",
        "plateau_batch_size": plateau,
        "gain_at_next_batch_size": gain,
        "best_batch_size": best["batch_size"],
        "best_throughput_images_per_s": best["throughput_mean"],
        "speedup_best_vs_batch1": best["throughput_mean"] / summary_rows[0]["throughput_mean"],
        "preflight": conditions,
        "monitor": monitor.summary(),
    }, "throughput_summary.json")
    print(f"Throughput stops improving significantly at batch size {plateau} "
          f"(next doubling gains {gain:.1%})" if gain is not None else "No plateau within the sweep")


if __name__ == "__main__":
    main()
