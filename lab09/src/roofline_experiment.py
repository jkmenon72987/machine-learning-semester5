"""
Lab 9 - Task 5: Roofline-style experiment.

Part A - FP32 matrix multiplication C = A @ B for n in [128 ... 2048]:
    achieved FLOP/s = 2 * n^3 / time          (n multiplies + n adds per output)
    arithmetic intensity (ideal, each matrix moved once) = 2n^3 / (3 * 4 * n^2) = n/6 FLOP/byte
Part B - FP32 element-wise addition c = a + b (preallocated output):
    achieved bandwidth = 3 * 4 * N / time     (read a, read b, write c; 4 bytes each)
    arithmetic intensity = N / (12 N) = 1/12 FLOP/byte
Part C - peak values derived from published specifications (labelled estimates).
Part D - classification: a workload is memory-bound if its arithmetic intensity
    is below the ridge point (peak FLOP/s / measured bandwidth), compute-bound if above.

Timing: warm-up, then repeat until >= min_repeats and >= min_seconds; the median
time is used. torch.matmul / torch.add run on PyTorch's CPU kernels (MKL / ATen).

Outputs:
    results/roofline_results.csv   (one row per workload, size and thread count)
    results/roofline_summary.json  (peak estimate, sources, ridge point, classification)
"""

import statistics
import time

import torch

from common import CONFIG, RunMonitor, preflight, save_csv, save_json, set_seed, torch_threads

SETTINGS = CONFIG["roofline"]


def time_op(function):
    """Median wall time (s) of `function()` after warm-up, plus the repetition count."""
    for _ in range(SETTINGS["matmul_warmup"]):
        function()
    times, start = [], time.perf_counter()
    while len(times) < SETTINGS["min_repeats"] or time.perf_counter() - start < SETTINGS["min_seconds"]:
        t0 = time.perf_counter_ns()
        function()
        times.append((time.perf_counter_ns() - t0) / 1e9)
    return statistics.median(times), min(times), len(times)


def peak_estimate():
    """Theoretical FP32 peak from published specs (an estimate: AMD publishes no CPU FLOP/s)."""
    spec = CONFIG["peak_performance"]
    per_core_base = spec["fp32_flops_per_cycle_per_core"] * spec["base_clock_ghz"] * 1e9
    per_core_boost = spec["fp32_flops_per_cycle_per_core"] * spec["max_boost_clock_ghz"] * 1e9
    return {
        "cpu_model": "AMD Ryzen 5 7520U (Zen 2)",
        "cores": spec["cores"],
        "base_clock_ghz": spec["base_clock_ghz"],
        "max_boost_clock_ghz": spec["max_boost_clock_ghz"],
        "default_tdp_w": spec["default_tdp_w"],
        "fp32_flops_per_cycle_per_core": spec["fp32_flops_per_cycle_per_core"],
        "flops_per_cycle_derivation": "2 FMA pipes x 256 bit / 32 bit = 8 FP32 lanes x 2 FLOP per FMA = 32",
        "formula": "cores x FP32 FLOPs/cycle/core x clock",
        "status": "THEORETICAL ESTIMATE derived from specifications - not published by AMD and not measured",
        "peak_gflops_1core_base": per_core_base / 1e9,
        "peak_gflops_1core_boost": per_core_boost / 1e9,
        "peak_gflops_4core_base": spec["cores"] * per_core_base / 1e9,
        "peak_gflops_4core_boost": spec["cores"] * per_core_boost / 1e9,
        "sources": {
            "cores_clocks_tdp": spec["source_cpu_specs"],
            "fp_pipes_primary": spec["source_fp_pipes"] +
                                " - FP multiplication and FMA on pipes P0 and P1; execution units 256 bits wide on Zen 2",
            "flops_per_cycle_secondary": spec["source_flops_per_cycle"] +
                               " (table 'Floating-point operations per clock cycle per core': Zen 2, AVX2 & FMA 256-bit, FP32 = 32)",
        },
        "assumptions": [
            "AMD does not publish a peak FLOP/s figure for this CPU; the value is derived, not published.",
            "4 cores: AMD lists 4 cores / 8 threads; SMT threads share their core's FMA pipes, so they add no peak FLOPs.",
            "Assumes the Ryzen 5 7520U (AMD: 'Processor Architecture Zen 2') has the standard Zen 2 FP unit (2 x 256-bit FMA).",
            "Base clock 2.8 GHz is used because it is the guaranteed clock; the real all-core AVX2 clock under the 15 W limit was not fixed and may be higher or lower (see measured effective clocks).",
            "Assumes both 256-bit FMA pipes are busy every cycle on every core (never reached in practice).",
            "The boost clock (4.3 GHz) is a single/lightly-threaded maximum; all-core clocks under the 15 W limit are lower, so the base-clock value is the more realistic multi-core ceiling.",
            "The 486 GFLOPS figure seen in some tables for the 7520U belongs to its integrated Radeon 610M GPU, not the CPU, and is not used.",
            "No published peak memory bandwidth was found (AMD lists LPDDR5-5500, 2 channels, but not the bus width), so the memory roof uses the measured bandwidth.",
        ],
    }


def main():
    set_seed()
    conditions = preflight("task5_roofline")
    rows = []
    monitor = RunMonitor("task5_roofline").__enter__()

    # --- Part A: matrix multiplication ----------------------------------
    for threads in SETTINGS["matmul_threads"]:
        with torch_threads(threads):
            for n in SETTINGS["matmul_sizes"]:
                a, b = torch.randn(n, n), torch.randn(n, n)
                c = torch.empty(n, n)
                median_s, best_s, repeats = time_op(lambda: torch.matmul(a, b, out=c))
                flops = 2 * n ** 3
                rows.append({
                    "workload": "matmul", "size": n, "threads": threads, "elements_or_n": n,
                    "flops": flops, "bytes_moved_ideal": 3 * 4 * n * n,
                    "arithmetic_intensity_flop_per_byte": flops / (3 * 4 * n * n),
                    "repeats": repeats, "median_time_s": median_s, "best_time_s": best_s,
                    "achieved_gflops": flops / median_s / 1e9,
                    "achieved_bandwidth_gbs": 3 * 4 * n * n / median_s / 1e9,
                })
                print(f"matmul n={n:5d} threads={threads}: {median_s * 1e3:9.3f} ms  "
                      f"{rows[-1]['achieved_gflops']:7.1f} GFLOP/s  ({repeats} reps)")
                del a, b, c

    # --- Part B: element-wise addition ----------------------------------
    for threads in SETTINGS["matmul_threads"]:
        with torch_threads(threads):
            for n_elements in SETTINGS["add_sizes"]:
                a, b = torch.randn(n_elements), torch.randn(n_elements)
                c = torch.empty(n_elements)
                median_s, best_s, repeats = time_op(lambda: torch.add(a, b, out=c))
                bytes_moved = 3 * 4 * n_elements
                rows.append({
                    "workload": "elementwise_add", "size": n_elements, "threads": threads,
                    "elements_or_n": n_elements, "flops": n_elements, "bytes_moved_ideal": bytes_moved,
                    "arithmetic_intensity_flop_per_byte": n_elements / bytes_moved,
                    "repeats": repeats, "median_time_s": median_s, "best_time_s": best_s,
                    "achieved_gflops": n_elements / median_s / 1e9,
                    "achieved_bandwidth_gbs": bytes_moved / median_s / 1e9,
                })
                print(f"add N={n_elements:9d} ({bytes_moved / 2 ** 20:7.1f} MiB moved) threads={threads}: "
                      f"{median_s * 1e3:8.3f} ms  {rows[-1]['achieved_bandwidth_gbs']:6.1f} GB/s")
                del a, b, c

    monitor.__exit__(None, None, None)
    save_csv(rows, "roofline_results.csv")

    # --- Parts C + D: peak, ridge point, classification -----------------
    peak = peak_estimate()
    dram_adds = [r for r in rows if r["workload"] == "elementwise_add" and r["threads"] == 4
                 and r["bytes_moved_ideal"] > 64 * 2 ** 20]   # far beyond the 4 MB L3
    measured_bw = max(r["achieved_bandwidth_gbs"] for r in dram_adds)
    ridge_base = peak["peak_gflops_4core_base"] / measured_bw
    best_matmul = max((r for r in rows if r["workload"] == "matmul" and r["threads"] == 4),
                      key=lambda r: r["achieved_gflops"])
    best_matmul_1t = max((r for r in rows if r["workload"] == "matmul" and r["threads"] == 1),
                         key=lambda r: r["achieved_gflops"])
    largest_add = max(dram_adds, key=lambda r: r["size"])

    classification = []
    for r in rows:
        if r["threads"] != 4:
            continue
        intensity = r["arithmetic_intensity_flop_per_byte"]
        bound = "compute-bound" if intensity > ridge_base else "memory-bound"
        attainable = min(peak["peak_gflops_4core_base"], intensity * measured_bw)
        classification.append({
            "workload": r["workload"], "size": r["size"],
            "arithmetic_intensity": intensity, "achieved_gflops": r["achieved_gflops"],
            "roofline_attainable_gflops": attainable,
            "fraction_of_attainable": r["achieved_gflops"] / attainable,
            "classification": bound,
        })

    save_json({
        "task": "Task 5 - roofline-style experiment",
        "formulas": {"matmul_flops_per_s": "2 * n^3 / time",
                     "add_bandwidth_bytes_per_s": "3 * 4 * N / time",
                     "matmul_intensity": "2n^3 / (12 n^2) = n/6 FLOP/byte (each matrix moved once)",
                     "add_intensity": "N / (12 N) = 1/12 FLOP/byte"},
        "timing": f"warm-up {SETTINGS['matmul_warmup']}, then repeat until >= {SETTINGS['min_repeats']} "
                  f"runs and >= {SETTINGS['min_seconds']} s; median time reported",
        "peak_performance": peak,
        "measured_memory_bandwidth_gbs": measured_bw,
        "measured_bandwidth_basis": f"element-wise add, N = {largest_add['size']:,} "
                                    f"({largest_add['bytes_moved_ideal'] / 2 ** 20:.0f} MiB moved), 4 threads; arrays >> 4 MB L3",
        "ridge_point_flop_per_byte_base_clock": ridge_base,
        "best_matmul_4_threads": {"n": best_matmul["size"], "gflops": best_matmul["achieved_gflops"],
                                  "fraction_of_peak_base": best_matmul["achieved_gflops"] / peak["peak_gflops_4core_base"],
                                  "fraction_of_peak_boost": best_matmul["achieved_gflops"] / peak["peak_gflops_4core_boost"]},
        "best_matmul_1_thread": {"n": best_matmul_1t["size"], "gflops": best_matmul_1t["achieved_gflops"],
                                 "fraction_of_1core_peak_boost": best_matmul_1t["achieved_gflops"] / peak["peak_gflops_1core_boost"]},
        "largest_add": {"N": largest_add["size"], "gflops": largest_add["achieved_gflops"],
                        "bandwidth_gbs": largest_add["achieved_bandwidth_gbs"],
                        "fraction_of_peak_base_flops": largest_add["achieved_gflops"] / peak["peak_gflops_4core_base"]},
        "classification_4_threads": classification,
        "preflight": conditions,
        "monitor": monitor.summary(),
    }, "roofline_summary.json")
    print(f"Measured DRAM bandwidth {measured_bw:.1f} GB/s; ridge point {ridge_base:.1f} FLOP/byte; "
          f"best matmul {best_matmul['achieved_gflops']:.1f} GFLOP/s "
          f"({best_matmul['achieved_gflops'] / peak['peak_gflops_4core_base']:.0%} of base-clock peak)")


if __name__ == "__main__":
    main()
