"""
Lab 9 - Plots for all tasks (reads only saved measurement files).

    plots/latency_histogram.png            Task 2
    plots/throughput_vs_batch_size.png     Task 3
    plots/thread_scaling_speedup.png       Task 4
    plots/roofline_matmul_performance.png  Task 5 A
    plots/roofline_memory_bandwidth.png    Task 5 B
    plots/roofline_chart.png               Task 5 D
    plots/energy_training_vs_inference.png Task 6
    plots/pytorch_vs_onnx.png              Task 7
"""

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PLOTS_DIR, RESULTS_DIR, load_json, rel

BLUE, ORANGE, GREY, INK = "#2a78d6", "#eb6834", "#8a8a85", "#2b2b2a"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b4ad",
    "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 11, "axes.labelsize": 10, "legend.frameon": False, "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "lines.linewidth": 2, "lines.markersize": 7,
})


def save(fig, name):
    path = PLOTS_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {rel(path)}")


def latency_histogram():
    raw = pd.read_csv(RESULTS_DIR / "latency_measurements.csv")
    summary = load_json("latency_summary.json")
    measured = raw[raw.phase == "measured"].latency_ms
    stats = summary["measured"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    left.hist(measured, bins=30, color=BLUE, edgecolor="white", linewidth=1)
    for key, style in (("p50_ms", "-"), ("p95_ms", "--"), ("p99_ms", ":")):
        left.axvline(stats[key], color=INK, linestyle=style, linewidth=1.5,
                     label=f"{key[:3]} = {stats[key]:.3f} ms")
    left.set_xlabel("Single-sample latency (ms)")
    left.set_ylabel("Count (of 100 measured runs)")
    left.set_title("Task 2: latency distribution (batch 1, 4 threads, after 10 warm-up)")
    left.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0))

    warm = raw[raw.phase == "warmup"]
    right.plot(range(1, len(warm) + 1), warm.latency_ms, "o-", color=ORANGE, label="warm-up (excluded)")
    right.plot(range(len(warm) + 1, len(raw) + 1), measured, "o-", color=BLUE, markersize=3,
               linewidth=1, label="measured")
    cold = summary["cold_start"]["first_inference_ms"]
    right.scatter([0] * len(cold), cold, marker="D", s=40, color=INK, zorder=3,
                  label=f"first inference, fresh process (n={len(cold)})")
    right.set_yscale("log")
    right.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    right.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    right.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    right.set_xlabel("Inference number within the process")
    right.set_ylabel("Latency (ms, log scale)")
    right.set_title("Cold start: first inferences are slower")
    right.legend(loc="upper right")
    save(fig, "latency_histogram.png")


def throughput_plot():
    summary = load_json("throughput_summary.json")
    table = pd.DataFrame(summary["per_batch_size"])
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    err = [table.throughput_mean - table.throughput_min, table.throughput_max - table.throughput_mean]
    ax.errorbar(table.batch_size, table.throughput_mean, yerr=err, fmt="o-", color=BLUE, capsize=4,
                label=f"mean of {summary['trials']} trials (bars: min-max)")
    plateau = summary["plateau_batch_size"]
    y = table.set_index("batch_size").throughput_mean[plateau]
    ax.annotate(f"gains < 10% beyond batch {plateau}", (plateau, y), xytext=(plateau / 6, y * 1.06),
                arrowprops={"arrowstyle": "->", "color": INK}, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(table.batch_size, [str(b) for b in table.batch_size])
    ax.set_ylim(0, table.throughput_max.max() * 1.15)
    ax.set_xlabel("Batch size (images per forward pass, log2 scale)")
    ax.set_ylabel("Throughput (images per second)")
    ax.set_title("Task 3: throughput vs batch size (PyTorch, 4 threads)")
    ax.legend(loc="lower right")
    save(fig, "throughput_vs_batch_size.png")


def thread_plot():
    table = pd.read_csv(RESULTS_DIR / "thread_scaling_results.csv")
    threads = sorted(table.threads.unique())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(threads, threads, "--", color=GREY, label="ideal linear speedup (= threads)")
    for batch_size, color, marker in ((1, BLUE, "o"), (64, ORANGE, "s")):
        part = table[table.batch_size == batch_size]
        ax.plot(part.threads, part.speedup, marker=marker, color=color,
                label=f"actual, batch {batch_size}")
    ax.axvline(4, color=GREY, linewidth=1, linestyle=":")
    ax.text(4.1, max(threads) * 0.92, "4 physical cores", fontsize=8, color=INK)
    ax.set_xticks(threads, [f"{t}\n(max)" if t == max(threads) else str(t) for t in threads])
    ax.set_xlabel("PyTorch intra-op threads")
    ax.set_ylabel("Speedup vs 1 thread (x, median latency)")
    ax.set_title("Task 4: CPU thread scaling vs ideal")
    ax.legend(loc="upper left")
    save(fig, "thread_scaling_speedup.png")


def roofline_plots():
    table = pd.read_csv(RESULTS_DIR / "roofline_results.csv")
    summary = load_json("roofline_summary.json")
    peak = summary["peak_performance"]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for threads, color, marker in ((1, BLUE, "o"), (4, ORANGE, "s")):
        part = table[(table.workload == "matmul") & (table.threads == threads)]
        ax.plot(part["size"], part.achieved_gflops, marker=marker, color=color, label=f"measured, {threads} thread(s)")
    for value, text, style in ((peak["peak_gflops_4core_base"], "est. peak, 4 cores @ 2.8 GHz", "--"),
                               (peak["peak_gflops_1core_boost"], "est. peak, 1 core @ 4.3 GHz", ":")):
        ax.axhline(value, color=GREY, linestyle=style, linewidth=1.5, label=f"{text}: {value:.0f} GFLOP/s")
    ax.set_xscale("log", base=2)
    sizes = sorted(table[table.workload == "matmul"]["size"].unique())
    ax.set_xticks(sizes, [str(s) for s in sizes])
    ax.set_ylim(0, peak["peak_gflops_4core_base"] * 1.15)
    ax.set_xlabel("Matrix size n (n x n FP32, log2 scale)")
    ax.set_ylabel("Achieved GFLOP/s  (2n³ / time)")
    ax.set_title("Task 5A: matrix multiplication performance")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.84), fontsize=8)
    save(fig, "roofline_matmul_performance.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for threads, color, marker in ((1, BLUE, "o"), (4, ORANGE, "s")):
        part = table[(table.workload == "elementwise_add") & (table.threads == threads)]
        ax.plot(part.bytes_moved_ideal / 2 ** 20, part.achieved_bandwidth_gbs, marker=marker, color=color,
                label=f"measured, {threads} thread(s)")
    for size_mib, text in ((2, "L2 total 2 MB"), (4, "L3 4 MB")):
        ax.axvline(size_mib, color=GREY, linestyle=":", linewidth=1.2)
        ax.text(size_mib * 1.08, 5, text, fontsize=8, color=INK, rotation=90)
    ax.set_xscale("log")
    ax.set_xlabel("Data moved per add, 3 x 4 x N bytes (MiB, log scale)")
    ax.set_ylabel("Achieved bandwidth (GB/s)  (3·4·N / time)")
    ax.set_title("Task 5B: element-wise add memory bandwidth")
    ax.legend(loc="upper right")
    save(fig, "roofline_memory_bandwidth.png")

    # Roofline-style chart (log-log), 4 threads.
    bandwidth = summary["measured_memory_bandwidth_gbs"]
    compute = peak["peak_gflops_4core_base"]
    intensity = np.logspace(-2, 3, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(intensity, np.minimum(compute, intensity * bandwidth), color=GREY, linestyle="--",
            label=f"roof: min(est. peak {compute:.0f} GFLOP/s, measured {bandwidth:.1f} GB/s x AI)")
    ridge = summary["ridge_point_flop_per_byte_base_clock"]
    ax.axvline(ridge, color=GREY, linewidth=1, linestyle=":")
    ax.text(ridge * 1.1, 0.3, f"ridge ≈ {ridge:.0f} FLOP/byte", fontsize=8, color=INK)
    four = table[table.threads == 4]
    mm, add = four[four.workload == "matmul"], four[four.workload == "elementwise_add"]
    ax.scatter(mm.arithmetic_intensity_flop_per_byte, mm.achieved_gflops, color=BLUE, s=50, zorder=3,
               label="matmul n=128...2048 (compute-bound)")
    ax.scatter(add.arithmetic_intensity_flop_per_byte, add.achieved_gflops, color=ORANGE, marker="s", s=50,
               zorder=3, label="element-wise add, all N (memory-bound)")
    ax.annotate("small N fit in L2/L3 cache:\nabove the DRAM roof", (1 / 12, add.achieved_gflops.max()),
                xytext=(0.15, 30), fontsize=8, arrowprops={"arrowstyle": "->", "color": INK})
    for _, r in mm.iterrows():
        ax.annotate(f"n={int(r['size'])}", (r.arithmetic_intensity_flop_per_byte, r.achieved_gflops),
                    xytext=(4, -12), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Arithmetic intensity (FLOP per byte moved, log scale)")
    ax.set_ylabel("Performance (GFLOP/s, log scale)")
    ax.set_title("Task 5D: roofline-style classification (4 threads)")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "roofline_chart.png")


def energy_plot():
    data = load_json("energy_carbon_results.json")
    labels = ["Training run\n(5 epochs)", "Inference run\n(10,000 images)"]
    primary = [data[k]["energy"]["primary_tdp_15w"]["energy_kwh"] * 1000 for k in ("training", "inference")]
    reference = [data[k]["energy"]["reference_codecarbon_default"]["energy_kwh"] * 1000 for k in ("training", "inference")]
    x = np.arange(2)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.bar(x - 0.2, primary, 0.38, color=BLUE, label="assumed CPU power 7.5 W (50% of AMD's 15 W TDP)")
    ax.bar(x + 0.2, reference, 0.38, color=ORANGE, label="assumed CPU power 42.5 W (CodeCarbon default, 85 W TDP)")
    for xi, value in list(zip(x - 0.2, primary)) + list(zip(x + 0.2, reference)):
        ax.text(xi, value, f"{value:.3g} Wh", ha="center", va="bottom", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Estimated energy (Wh, log scale)\n= assumed power x measured duration")
    ax.set_title("Task 6: estimated energy (CodeCarbon constant-power mode, not measured)")
    ax.legend(loc="center right", fontsize=8)
    save(fig, "energy_training_vs_inference.png")


def onnx_plot():
    table = pd.read_csv(RESULTS_DIR / "pytorch_onnx_results.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
    names = {"pytorch": ("PyTorch", BLUE, "o"), "onnxruntime": ("ONNX Runtime", ORANGE, "s")}
    for i, (runtime, (label, color, marker)) in enumerate(names.items()):
        part = table[(table.runtime == runtime) & (table.batch_size == 1)]
        for j, key in enumerate(("p50_ms", "p95_ms", "p99_ms")):
            xs = np.full(len(part), j * 3 + i) + np.linspace(-0.25, 0.25, len(part))
            left.scatter(xs, part[key], color=color, marker=marker, s=36,
                         label=label if j == 0 else None)
    left.set_xticks([0.5, 3.5, 6.5], ["p50", "p95", "p99"])
    left.set_ylim(bottom=0)
    left.set_ylabel("Single-sample latency (ms)")
    left.set_title("Batch 1: percentiles of each of 5 independent runs")
    left.legend(loc="upper center", bbox_to_anchor=(0.6, 1.0))
    for runtime, (label, color, marker) in names.items():
        grouped = table[table.runtime == runtime].groupby("batch_size").throughput_images_per_s
        mean, low, high = grouped.mean(), grouped.min(), grouped.max()
        right.errorbar(mean.index, mean, yerr=[mean - low, high - mean], fmt=marker + "-", color=color,
                       capsize=4, label=f"{label} (mean, min-max of 5 runs)")
    right.set_xscale("log", base=2)
    sizes = sorted(table.batch_size.unique())
    right.set_xticks(sizes, [str(s) for s in sizes])
    right.set_ylim(bottom=0)
    right.set_xlabel("Batch size (log2 scale)")
    right.set_ylabel("Throughput (images per second)")
    right.set_title("Throughput, same inputs, 4 threads each")
    right.legend(loc="lower right")
    fig.suptitle("Task 7: PyTorch vs ONNX Runtime under the same protocol", fontsize=11)
    save(fig, "pytorch_vs_onnx.png")


def reproducibility_plot():
    """Initial run (archived, no clock monitoring) vs controlled repeat."""
    initial = RESULTS_DIR / "initial_run"
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15, 4.4))
    for label, folder, color in (("initial run", initial, GREY), ("repeat (primary)", RESULTS_DIR, BLUE)):
        raw = pd.read_csv(folder / "latency_measurements.csv")
        a.hist(raw[raw.phase == "measured"].latency_ms, bins=25, alpha=0.6, color=color, label=label)
        tp = pd.read_csv(folder / "throughput_results.csv").groupby("batch_size").throughput_images_per_s
        b.errorbar(tp.mean().index, tp.mean(), yerr=[tp.mean() - tp.min(), tp.max() - tp.mean()],
                   fmt="o-", color=color, capsize=3, label=label)
    a.set_xlabel("Single-sample latency (ms)")
    a.set_ylabel("Count (of 100)")
    a.set_title("Task 2: batch-1 latency distribution")
    a.legend()
    b.set_xscale("log", base=2)
    sizes = sorted(pd.read_csv(RESULTS_DIR / "throughput_results.csv").batch_size.unique())
    b.set_xticks(sizes, [str(s) for s in sizes])
    b.set_ylim(bottom=0)
    b.set_xlabel("Batch size (log2 scale)")
    b.set_ylabel("Throughput (images/s), mean, min-max of 3 trials")
    b.set_title("Task 3: throughput")
    b.legend(loc="lower right")
    rows = pd.read_csv(RESULTS_DIR / "pytorch_onnx_results.csv")
    rows = rows[rows.batch_size == 32]
    for runtime, color, marker, label in (("pytorch", BLUE, "o", "PyTorch"), ("onnxruntime", ORANGE, "s", "ONNX Runtime")):
        part = rows[rows.runtime == runtime]
        c.scatter(part.effective_clock_mhz / 1000, part.p50_ms, color=color, marker=marker, s=45, label=label)
    c.set_xlabel("Mean effective CPU clock during the run (GHz)")
    c.set_ylabel("p50 latency per batch of 32 (ms)")
    c.set_title("Task 7 repeat: per-run p50 vs measured clock")
    c.set_ylim(bottom=0)
    c.legend()
    fig.suptitle("Reproducibility: initial run vs controlled repeat (clock monitored in the repeat only)", fontsize=11)
    save(fig, "initial_vs_repeat.png")


def main():
    for function in (latency_histogram, throughput_plot, thread_plot, roofline_plots, energy_plot, onnx_plot,
                     reproducibility_plot):
        try:
            function()
        except FileNotFoundError as error:
            print(f"Skipped {function.__name__}: missing {error.filename}")


if __name__ == "__main__":
    main()
