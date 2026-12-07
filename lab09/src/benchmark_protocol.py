"""
Lab 9 - Task 1: Controlled benchmark protocol.

Run this FIRST. It
  1. inspects the real hardware/software environment -> results/hardware_environment.json
  2. stores the written protocol (benchmark_protocol.md) and its parameters in
     machine-readable form, with a SHA-256 of the document and a check that no
     measurement files existed yet -> results/benchmark_protocol.json
"""

import hashlib
import time

from common import (CONFIG, LAB_DIR, PROTOCOL, RESULTS_DIR, _powershell, hardware_environment,
                    preflight, save_json)

MEASUREMENT_FILES = [
    "latency_measurements.csv", "latency_summary.json", "throughput_results.csv",
    "thread_scaling_results.csv", "roofline_results.csv", "energy_carbon_results.json",
    "pytorch_onnx_results.csv",
]

# Chapter 12.4 benchmark components, mapped to where this protocol satisfies them.
CHECKLIST = {
    "problem_definition": "Single-sample inference latency percentiles and throughput of the Fashion-MNIST CNN on a laptop CPU (protocol section 1)",
    "dataset": "Fashion-MNIST test set, fixed seed-42 sample of real images, identical preprocessing (section 4)",
    "model_selection": "Trained Lab 7 OversizedCNN (FP32) and its validated Lab 8 ONNX export (section 3)",
    "evaluation_metrics": "p50/p95/p99 latency, throughput, speedup, FLOP/s, bandwidth, energy, CO2 (section 5)",
    "benchmark_harness": "perf_counter_ns, 10 warm-up, 100 repetitions, raw samples saved, fresh processes for cold start and runtime comparison (section 6)",
    "system_specification": "Inspected hardware/software recorded in hardware_environment.json (section 2)",
    "run_rules": "AC power, closed applications, fixed power plan, sequential runs, pre-flight check logged (section 7)",
    "result_interpretation": "Percentiles and distributions, differences judged against run-to-run variation, estimates labelled (section 9)",
}


def main():
    already_measured = [name for name in MEASUREMENT_FILES if (RESULTS_DIR / name).exists()]

    environment = hardware_environment()
    environment["computer_manufacturer"] = _powershell("(Get-CimInstance Win32_ComputerSystem).Manufacturer")
    save_json(environment, "hardware_environment.json")

    document = (LAB_DIR / "benchmark_protocol.md").read_bytes()
    save_json({
        "task": "Task 1 - controlled benchmark protocol",
        "document": "lab09/benchmark_protocol.md",
        "document_sha256": hashlib.sha256(document).hexdigest(),
        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "written_before_measurements": not already_measured,
        "measurement_files_present_at_recording": already_measured,
        "workload": "single-sample inference, Fashion-MNIST CNN (OversizedCNN), FP32, CPU",
        "seed": CONFIG["seed"],
        "warmup_iterations": PROTOCOL["warmup_iterations"],
        "repetitions": PROTOCOL["repetitions"],
        "timer": PROTOCOL["timer"],
        "default_threads": PROTOCOL["default_threads"],
        "metrics": ["p50/p95/p99 latency (ms)", "throughput (images/s)"],
        "controlled_conditions": ["close unnecessary applications", "laptop on AC power",
                                  "same power plan", "no interaction during runs",
                                  "sequential experiments", "pre-flight check logged"],
        "chapter_12_4_checklist": CHECKLIST,
        "parameters": CONFIG,
        "preflight_at_recording": preflight("protocol"),
    }, "benchmark_protocol.json")
    print(f"Protocol written before measurements: {not already_measured}")
    print(f"CPU: {environment['cpu_model']} | {environment['physical_cores']} cores / "
          f"{environment['logical_threads']} threads | RAM {environment['ram_total_gb']} GB | "
          f"torch {environment['torch']} CPU-only={environment['torch_cpu_only']}")


if __name__ == "__main__":
    main()
