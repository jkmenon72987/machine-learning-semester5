"""
Lab 9 - Task 2: Single-sample latency (p50, p95, p99) and cold-start effects.

Protocol: 10 warm-up + 100 timed single-image forward passes, seed-42 test
images, 4 PyTorch threads, perf_counter_ns. Every sample is saved.

Cold start: a "first inference" can only happen once per process, so 5 fresh
Python processes are started; each loads the model and times its first
10 inferences.

Outputs:
    results/latency_measurements.csv   raw warm-up + measured samples
    results/latency_cold_start.csv     first inferences in fresh processes
    results/latency_summary.json       statistics (recomputable from the CSV)
"""

import argparse
import json
import subprocess
import sys
import time

import torch

from common import (CONFIG, PROTOCOL, RunMonitor, benchmark_images, load_model, percentile_summary,
                    preflight, run_protocol, save_csv, save_json, set_protocol_threads,
                    set_seed, time_call_ms)

N_IMAGES = PROTOCOL["warmup_iterations"] + PROTOCOL["repetitions"]


def cold_start_worker():
    """Executed in a fresh process: time model load and the first inferences."""
    t0 = time.perf_counter_ns()
    set_seed()
    set_protocol_threads()
    model = load_model()
    load_ms = (time.perf_counter_ns() - t0) / 1e6
    images, _ = benchmark_images(10)
    with torch.inference_mode():
        first = [time_call_ms(model, images[i:i + 1]) for i in range(10)]
    print(json.dumps({"model_load_ms": load_ms, "first_inferences_ms": first}))


def main():
    set_seed()
    conditions = preflight("task2_latency")
    set_protocol_threads()

    # Effective clock + background CPU are recorded during the whole experiment.
    monitor = RunMonitor("task2_latency").__enter__()
    monitor.mark("cold_start")

    # --- Cold start in fresh processes ----------------------------------
    cold_rows, first_inference = [], []
    for process_id in range(CONFIG["latency"]["cold_start_processes"]):
        output = subprocess.run([sys.executable, __file__, "--cold-start-worker"],
                                capture_output=True, text=True, check=True).stdout
        result = json.loads(output.strip().splitlines()[-1])
        first_inference.append(result["first_inferences_ms"][0])
        for i, value in enumerate(result["first_inferences_ms"]):
            cold_rows.append({"process": process_id + 1, "inference_number": i + 1,
                              "latency_ms": value, "model_load_ms": result["model_load_ms"]})
        print(f"fresh process {process_id + 1}: first inference {result['first_inferences_ms'][0]:.2f} ms, "
              f"2nd {result['first_inferences_ms'][1]:.2f} ms")

    # --- Protocol run: 10 warm-up + 100 measured -------------------------
    model = load_model()
    images, indices = benchmark_images(N_IMAGES)
    inputs = [images[i:i + 1] for i in range(N_IMAGES)]
    monitor.mark("protocol_run")
    with torch.inference_mode():
        warm, measured = run_protocol(model, inputs)
    monitor.__exit__(None, None, None)

    rows = ([{"phase": "warmup", "iteration": i + 1, "latency_ms": v, "test_image_index": indices[i]}
             for i, v in enumerate(warm)] +
            [{"phase": "measured", "iteration": i + 1, "latency_ms": v,
              "test_image_index": indices[len(warm) + i]} for i, v in enumerate(measured)])
    save_csv(rows, "latency_measurements.csv")
    save_csv(cold_rows, "latency_cold_start.csv")

    stats = percentile_summary(measured)
    total_seconds = sum(measured) / 1000
    warm_stats = percentile_summary(first_inference)
    summary = {
        "task": "Task 2 - single-sample latency",
        "model": CONFIG["model"]["architecture"],
        "checkpoint": CONFIG["model"]["checkpoint"],
        "batch_size": 1,
        "threads": torch.get_num_threads(),
        "warmup_iterations": len(warm),
        "repetitions": len(measured),
        "timer": PROTOCOL["timer"],
        "measured": stats,
        "throughput_images_per_s": len(measured) / total_seconds,
        "warmup_in_process_ms": warm,
        "first_warmup_over_p50": warm[0] / stats["p50_ms"],
        "cold_start": {
            "fresh_processes": len(first_inference),
            "first_inference_ms": first_inference,
            "first_inference_median_ms": warm_stats["p50_ms"],
            "first_inference_over_steady_p50": warm_stats["p50_ms"] / stats["p50_ms"],
            "model_load_ms_median": percentile_summary(
                [r["model_load_ms"] for r in cold_rows if r["inference_number"] == 1])["p50_ms"],
        },
        "slowest_measured_iterations": sorted(
            [{"iteration": i + 1, "latency_ms": v} for i, v in enumerate(measured)],
            key=lambda r: -r["latency_ms"])[:5],
        "preflight": conditions,
        "monitor": {**monitor.summary(), "segment_mean_clock_mhz": monitor.segment_clocks()},
    }
    save_json(summary, "latency_summary.json")
    print(f"p50 {stats['p50_ms']:.3f} ms | p95 {stats['p95_ms']:.3f} ms | p99 {stats['p99_ms']:.3f} ms | "
          f"mean {stats['mean_ms']:.3f} ms | throughput {summary['throughput_images_per_s']:.1f} img/s")
    print(f"warm-up #1 {warm[0]:.2f} ms; fresh-process first inference median "
          f"{warm_stats['p50_ms']:.2f} ms ({summary['cold_start']['first_inference_over_steady_p50']:.1f}x p50)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold-start-worker", action="store_true")
    if parser.parse_args().cold_start_worker:
        cold_start_worker()
    else:
        main()
