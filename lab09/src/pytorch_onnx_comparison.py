"""
Lab 9 - Task 7: PyTorch vs ONNX Runtime under the same protocol.

Same trained model (Lab 7 checkpoint and its validated Lab 8 ONNX export),
same preprocessed seed-42 test images, same batch sizes, same CPU, same thread
count (4 intra-op threads for both), same warm-up (10) and repetitions (100).

Run-to-run variation: each runtime is measured in 5 independent fresh Python
processes. Runs are interleaved and the starting runtime alternates
(PT, ORT | ORT, PT | ...), so slow drift affects both runtimes equally.
Statistics (protocol amendment 1): the observations compared are the 5
per-run p50 values of each runtime (one per independent process; the 100
samples inside a run are NOT treated as independent). Primary test: exact
two-sided Mann-Whitney U (no normality assumption; with 5 vs 5 runs the
smallest possible p is 2/252 = 0.0079, reached only by complete separation).
Secondary: Welch t-test (assumes normality) and a paired t-test on log p50 of
runs measured back-to-back (pairs share the same machine state). The effect
size is the geometric mean of the per-pair PyTorch/ORT ratios.

Outputs:
    results/pytorch_onnx_results.csv        per run x runtime x batch size statistics
    results/pytorch_onnx_raw_latency.csv    every batch-1 latency sample (raw)
    results/pytorch_onnx_summary.json       compatibility check, aggregates, verdicts
"""

import argparse
import json
import statistics
import subprocess
import sys

import numpy as np
import torch

from common import (CONFIG, PROJECT_ROOT, PROTOCOL, RunMonitor, benchmark_images, load_model,
                    percentile_summary, preflight, run_protocol, save_csv, save_json,
                    set_protocol_threads, set_seed)

try:
    import onnx
    import onnxruntime as ort
    from scipy import stats as scipy_stats
except ImportError as error:  # pragma: no cover - dependency message
    raise SystemExit(f"Missing dependency ({error}); see root requirements.txt") from error

ONNX_PATH = PROJECT_ROOT / CONFIG["model"]["onnx"]
SETTINGS = CONFIG["comparison"]
N_IMAGES = PROTOCOL["warmup_iterations"] + PROTOCOL["repetitions"]


def make_session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = PROTOCOL["default_threads"]   # same as PyTorch
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(ONNX_PATH), sess_options=options,
                                providers=["CPUExecutionProvider"])


def runner(runtime):
    """Return a callable doing one forward pass on a pre-built input."""
    if runtime == "pytorch":
        set_protocol_threads()
        model = load_model()
        return model, (lambda x: x)
    session = make_session()
    return (lambda x: session.run(None, {"input": x})), (lambda x: x.numpy())


def worker(runtime, run_id):
    """Fresh process: one complete protocol run for one runtime."""
    set_seed()
    forward, convert = runner(runtime)
    images, _ = benchmark_images(max(N_IMAGES, max(SETTINGS["batch_sizes"])))
    output = {"runtime": runtime, "run": run_id, "threads": PROTOCOL["default_threads"], "batches": {}}
    with torch.inference_mode():
        for batch_size in SETTINGS["batch_sizes"]:
            if batch_size == 1:
                inputs = [convert(images[i:i + 1].contiguous()) for i in range(N_IMAGES)]
            else:
                inputs = [convert(images[:batch_size].contiguous())]
            warm, measured = run_protocol(forward, inputs)
            output["batches"][str(batch_size)] = {"warmup_ms": warm, "measured_ms": measured}
    print(json.dumps(output))


def compatibility_check():
    """The ONNX model must compute the same function on the same inputs."""
    model = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(model)
    dims = [d.dim_param or d.dim_value for d in model.graph.input[0].type.tensor_type.shape.dim]
    images, _ = benchmark_images(64)
    with torch.inference_mode():
        reference = load_model()(images).numpy()
    onnx_out = make_session().run(None, {"input": images.numpy()})[0]
    max_diff = float(np.abs(reference - onnx_out).max())
    return {
        "onnx_file": CONFIG["model"]["onnx"],
        "onnx_input_shape": dims,
        "workload_input_shape": [1] + CONFIG["data"]["input_shape"],
        "shape_compatible": dims[1:] == CONFIG["data"]["input_shape"],
        "max_abs_difference_64_images": max_diff,
        "tolerance": SETTINGS["onnx_tolerance"],
        "outputs_match": bool(max_diff <= SETTINGS["onnx_tolerance"]),
        "top1_agreement": float((reference.argmax(1) == onnx_out.argmax(1)).mean()),
        "note": ("Lab 8 export replaces AdaptiveAvgPool2d(4x4) on the 7x7 map with an exact "
                 "constant-matrix pooling (P @ X @ P^T); weights unchanged, input fixed at 28x28, "
                 "batch dynamic - identical to this workload."),
    }


def verdict(pt_values, ort_values):
    """Compare per-run p50 values (lists ordered by run number; same index = back-to-back pair)."""
    pt, ort = np.asarray(pt_values), np.asarray(ort_values)
    overlap = not (pt.max() < ort.min() or ort.max() < pt.min())
    mwu = scipy_stats.mannwhitneyu(pt, ort, alternative="two-sided", method="exact")
    welch = scipy_stats.ttest_ind(pt, ort, equal_var=False)
    paired = scipy_stats.ttest_rel(np.log(pt), np.log(ort))
    ratios = pt / ort
    exceeds = bool(mwu.pvalue < 0.05)
    return {
        "observations": "5 per-run p50 values per runtime (independent fresh processes)",
        "pytorch_p50_per_run_ms": pt.tolist(), "onnxruntime_p50_per_run_ms": ort.tolist(),
        "pytorch_p50_mean_ms": float(pt.mean()), "onnxruntime_p50_mean_ms": float(ort.mean()),
        "pytorch_p50_run_std_ms": float(pt.std(ddof=1)), "onnxruntime_p50_run_std_ms": float(ort.std(ddof=1)),
        "pytorch_p50_run_cv": float(pt.std(ddof=1) / pt.mean()), "onnxruntime_p50_run_cv": float(ort.std(ddof=1) / ort.mean()),
        "pytorch_p50_run_range_ms": [float(pt.min()), float(pt.max())],
        "onnxruntime_p50_run_range_ms": [float(ort.min()), float(ort.max())],
        "difference_of_means_ms": float(pt.mean() - ort.mean()),
        "per_pair_ratio_pytorch_over_ort": ratios.round(3).tolist(),
        "geometric_mean_ratio": float(np.exp(np.log(ratios).mean())),
        "ranges_overlap": bool(overlap),
        "mann_whitney_u": float(mwu.statistic), "mann_whitney_exact_p_two_sided": float(mwu.pvalue),
        "welch_t_statistic": float(welch.statistic), "welch_p_value": float(welch.pvalue),
        "paired_log_t_p_value": float(paired.pvalue),
        "difference_exceeds_run_to_run_variation": exceeds,
        "faster_runtime": ("ONNX Runtime" if ort.mean() < pt.mean() else "PyTorch") if exceeds else "no significant difference",
    }


def main():
    set_seed()
    conditions = preflight("task7_pytorch_vs_onnx")
    compat = compatibility_check()
    print(f"Compatibility: shape {compat['onnx_input_shape']} vs {compat['workload_input_shape']}, "
          f"max diff {compat['max_abs_difference_64_images']:.2e} -> {'OK' if compat['outputs_match'] else 'MISMATCH'}")
    if not (compat["outputs_match"] and compat["shape_compatible"]):
        raise SystemExit("ONNX model does not match the PyTorch workload; comparison aborted.")

    rows, raw_rows = [], []
    monitor = RunMonitor("task7_pytorch_vs_onnx").__enter__()
    for run_id in range(1, SETTINGS["runs_per_runtime"] + 1):
        order = ["pytorch", "onnxruntime"] if run_id % 2 else ["onnxruntime", "pytorch"]
        for runtime in order:
            monitor.mark(f"{runtime}_{run_id}")
            output = subprocess.run([sys.executable, __file__, "--worker", runtime, str(run_id)],
                                    capture_output=True, text=True, check=True).stdout
            result = json.loads(output.strip().splitlines()[-1])
            for batch_size, data in result["batches"].items():
                batch_size = int(batch_size)
                s = percentile_summary(data["measured_ms"])
                rows.append({
                    "runtime": runtime, "run": run_id, "batch_size": batch_size,
                    "threads": result["threads"], "repetitions": s["count"],
                    "p50_ms": s["p50_ms"], "p95_ms": s["p95_ms"], "p99_ms": s["p99_ms"],
                    "mean_ms": s["mean_ms"], "std_ms": s["std_ms"],
                    "first_warmup_ms": data["warmup_ms"][0],
                    "throughput_images_per_s": batch_size * s["count"] / (sum(data["measured_ms"]) / 1000),
                })
                if batch_size == 1:
                    raw_rows += [{"runtime": runtime, "run": run_id, "phase": phase, "iteration": i + 1,
                                  "latency_ms": v}
                                 for phase, values in (("warmup", data["warmup_ms"]), ("measured", data["measured_ms"]))
                                 for i, v in enumerate(values)]
            b1 = [r for r in rows if r["runtime"] == runtime and r["run"] == run_id and r["batch_size"] == 1][0]
            print(f"run {run_id} {runtime:12s}: batch-1 p50 {b1['p50_ms']:.3f} ms p95 {b1['p95_ms']:.3f} "
                  f"p99 {b1['p99_ms']:.3f}")
    monitor.__exit__(None, None, None)
    clocks = monitor.segment_clocks()
    for row in rows:  # mean effective CPU clock during that runtime's run
        row["effective_clock_mhz"] = clocks.get(f"{row['runtime']}_{row['run']}")
    save_csv(rows, "pytorch_onnx_results.csv")
    save_csv(raw_rows, "pytorch_onnx_raw_latency.csv")

    per_batch = {}
    for batch_size in SETTINGS["batch_sizes"]:
        pick = lambda rt, key: [r[key] for r in rows if r["runtime"] == rt and r["batch_size"] == batch_size]  # noqa: E731
        entry = verdict(pick("pytorch", "p50_ms"), pick("onnxruntime", "p50_ms"))
        entry["pytorch_throughput_mean"] = statistics.mean(pick("pytorch", "throughput_images_per_s"))
        entry["onnxruntime_throughput_mean"] = statistics.mean(pick("onnxruntime", "throughput_images_per_s"))
        per_batch[str(batch_size)] = entry

    pooled = {}
    for runtime in ("pytorch", "onnxruntime"):
        samples = [r["latency_ms"] for r in raw_rows if r["runtime"] == runtime and r["phase"] == "measured"]
        pooled[runtime] = percentile_summary(samples)

    save_json({
        "task": "Task 7 - PyTorch vs ONNX Runtime",
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__},
        "settings": {"threads_both": PROTOCOL["default_threads"], "ort_execution_mode": "sequential",
                     "ort_inter_op_threads": 1, "ort_provider": "CPUExecutionProvider",
                     "warmup": PROTOCOL["warmup_iterations"], "repetitions": PROTOCOL["repetitions"],
                     "runs_per_runtime": SETTINGS["runs_per_runtime"], "batch_sizes": SETTINGS["batch_sizes"],
                     "run_order": "interleaved, alternating first runtime, fresh process per run"},
        "compatibility": compat,
        "decision_rule": ("difference exceeds run-to-run variation if the exact two-sided Mann-Whitney U test on the "
                          "5 vs 5 per-run p50 values gives p < 0.05 (amendment 1; the original rule - non-overlapping "
                          "ranges and Welch p < 0.05 - is still reported)"),
        "statistics_note": ("The 100 samples within a run are autocorrelated (shared machine state), so they are "
                            "not used as independent observations for any p-value."),
        "batch1_pooled_500_samples": pooled,
        "per_batch_size": per_batch,
        "preflight": conditions,
        "monitor": {**monitor.summary(), "per_run_mean_clock_mhz": clocks},
    }, "pytorch_onnx_summary.json")
    for batch_size, entry in per_batch.items():
        print(f"batch {batch_size:>3}: PyTorch p50 {entry['pytorch_p50_mean_ms']:.3f} ms vs ORT "
              f"{entry['onnxruntime_p50_mean_ms']:.3f} ms (geo-mean ratio {entry['geometric_mean_ratio']:.2f}x), "
              f"MWU p={entry['mann_whitney_exact_p_two_sided']:.4f}, Welch p={entry['welch_p_value']:.2g} "
              f"-> {entry['faster_runtime']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("RUNTIME", "RUN_ID"))
    arguments = parser.parse_args()
    if arguments.worker:
        worker(arguments.worker[0], int(arguments.worker[1]))
    else:
        main()
