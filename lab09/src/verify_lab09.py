"""
Lab 9 - Final verification.

Re-derives every reported statistic from the raw measurement files, checks that
all deliverables exist and plots open, that the protocol document is unchanged
since it was recorded, and that earlier labs and Git state are untouched.
Writes results/verification_report.json; exits non-zero on any failure.
"""

import hashlib
import subprocess
import sys

import matplotlib.image as mpimg
import numpy as np
import pandas as pd

from common import CONFIG, LAB_DIR, PROJECT_ROOT, RESULTS_DIR, load_json, save_json

checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": str(detail)})
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def git(*args):
    return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout.strip()


def main():
    results = ["hardware_environment.json", "benchmark_protocol.json", "latency_measurements.csv",
               "latency_cold_start.csv", "latency_summary.json", "throughput_results.csv",
               "throughput_summary.json", "thread_scaling_results.csv", "thread_scaling_summary.json",
               "roofline_results.csv", "roofline_summary.json", "energy_carbon_results.json",
               "codecarbon_emissions.csv", "pytorch_onnx_results.csv", "pytorch_onnx_raw_latency.csv",
               "pytorch_onnx_summary.json"]
    for name in results:
        path = RESULTS_DIR / name
        check(f"exists results/{name}", path.exists() and path.stat().st_size > 0)
    plots = ["latency_histogram.png", "throughput_vs_batch_size.png", "thread_scaling_speedup.png",
             "roofline_matmul_performance.png", "roofline_memory_bandwidth.png", "roofline_chart.png",
             "energy_training_vs_inference.png", "pytorch_vs_onnx.png", "initial_vs_repeat.png"]
    for name in plots:
        image = mpimg.imread(LAB_DIR / "plots" / name)
        check(f"plot opens {name}", image.ndim == 3 and image.shape[0] > 200, image.shape)
    for name in ("README.md", "report.md", "benchmark_protocol.md", "configs/config.yaml"):
        check(f"exists {name}", (LAB_DIR / name).exists())

    # Task 1
    protocol = load_json("benchmark_protocol.json")
    sha = hashlib.sha256((LAB_DIR / "benchmark_protocol.md").read_bytes()).hexdigest()
    check("T1 protocol recorded before any measurement", protocol["written_before_measurements"])
    check("T1 protocol document unchanged since recording", sha == protocol["document_sha256"])
    check("T1 seed 42 / warm-up 10 / repetitions 100",
          (protocol["seed"], protocol["warmup_iterations"], protocol["repetitions"]) == (42, 10, 100))
    check("T1 Chapter 12.4 checklist complete", len(protocol["chapter_12_4_checklist"]) == 8)

    # Task 2
    raw = pd.read_csv(RESULTS_DIR / "latency_measurements.csv")
    summary = load_json("latency_summary.json")
    measured = raw[raw.phase == "measured"].latency_ms.to_numpy()
    check("T2 10 warm-up + 100 measured samples",
          (raw.phase == "warmup").sum() == 10 and len(measured) == 100)
    for p in (50, 95, 99):
        check(f"T2 p{p} matches raw data", close(np.percentile(measured, p), summary["measured"][f"p{p}_ms"]),
              f"{summary['measured'][f'p{p}_ms']:.4f} ms")
    check("T2 throughput matches raw data",
          close(100 / (measured.sum() / 1000), summary["throughput_images_per_s"]))
    cold = pd.read_csv(RESULTS_DIR / "latency_cold_start.csv")
    check("T2 cold start from 5 fresh processes", cold.process.nunique() == 5)

    # Task 3
    tp = pd.read_csv(RESULTS_DIR / "throughput_results.csv")
    check("T3 all 8 batch sizes x 3 trials",
          sorted(tp.batch_size.unique()) == CONFIG["throughput"]["batch_sizes"] and len(tp) == 24)
    recomputed = tp.batch_size * tp.repetitions / tp.total_time_s
    check("T3 throughput = samples / total time", np.allclose(recomputed, tp.throughput_images_per_s))
    ts = load_json("throughput_summary.json")
    means = tp.groupby("batch_size").throughput_images_per_s.mean()
    check("T3 summary means match raw rows",
          all(close(means[r["batch_size"]], r["throughput_mean"]) for r in ts["per_batch_size"]))
    check("T3 plateau identified", ts["plateau_batch_size"] in CONFIG["throughput"]["batch_sizes"],
          ts["plateau_batch_size"])

    # Task 4
    th = pd.read_csv(RESULTS_DIR / "thread_scaling_results.csv")
    th_summary = load_json("thread_scaling_summary.json")
    check("T4 thread counts 1,2,4,8(max)", sorted(th.threads.unique()) == [1, 2, 4, 8])
    ok = True
    for batch_size, part in th.groupby("batch_size"):
        base = part[part.threads == 1].p50_ms.iloc[0]
        ok &= np.allclose(base / part.p50_ms, part.speedup) and np.allclose(part.ideal_speedup, part.threads)
    check("T4 speedup = T1/Tn and ideal = n", ok)
    check("T4 original thread setting restored", th_summary["threads_restored"])

    # Task 5
    rf = pd.read_csv(RESULTS_DIR / "roofline_results.csv")
    mm, add = rf[rf.workload == "matmul"], rf[rf.workload == "elementwise_add"]
    check("T5 matmul sizes 128..2048", sorted(mm["size"].unique()) == CONFIG["roofline"]["matmul_sizes"])
    check("T5 FLOP/s = 2n^3/time", np.allclose(2 * mm["size"] ** 3 / mm.median_time_s / 1e9, mm.achieved_gflops))
    check("T5 bandwidth = 3*4*N/time", np.allclose(12 * add["size"] / add.median_time_s / 1e9,
                                                    add.achieved_bandwidth_gbs))
    rs = load_json("roofline_summary.json")
    classes = {(c["workload"], c["classification"]) for c in rs["classification_4_threads"]}
    check("T5 matmul compute-bound, add memory-bound",
          classes == {("matmul", "compute-bound"), ("elementwise_add", "memory-bound")}, classes)
    check("T5 peak estimate has sources", all(rs["peak_performance"]["sources"].values()))

    # Task 6
    energy = load_json("energy_carbon_results.json")
    for workload in ("training", "inference"):
        block = energy[workload]["energy"]["primary_tdp_15w"]
        check(f"T6 {workload}: energy and CO2 measured",
              block["energy_kwh"] > 0 and block["emissions_kg_co2eq"] > 0 and block["duration_s"] > 0,
              f"{block['energy_kwh'] * 1000:.4f} Wh")
    check("T6 training = 5 epochs", len(energy["training"]["history"]) == 5)
    cc = pd.read_csv(RESULTS_DIR / "codecarbon_emissions.csv")
    check("T6 raw CodeCarbon log has both runs", len(cc) == 2)
    check("T6 primary carbon region is Poland", energy["country_iso_code"] == "POL"
          and set(cc.country_iso_code) == {"POL"}, energy["country_iso_code"])
    check("T6 measured vs assumed vs estimated documented", "what_is_measured" in energy)

    # Task 7
    raw7 = pd.read_csv(RESULTS_DIR / "pytorch_onnx_raw_latency.csv")
    s7 = load_json("pytorch_onnx_summary.json")
    check("T7 ONNX matches PyTorch within 1e-4", s7["compatibility"]["outputs_match"],
          f"{s7['compatibility']['max_abs_difference_64_images']:.2e}")
    check("T7 5 runs per runtime", raw7.groupby("runtime").run.nunique().to_dict() == {"onnxruntime": 5, "pytorch": 5})
    ok = True
    for runtime in ("pytorch", "onnxruntime"):
        values = raw7[(raw7.runtime == runtime) & (raw7.phase == "measured")].latency_ms
        for p in (50, 95, 99):
            ok &= close(np.percentile(values, p), s7["batch1_pooled_500_samples"][runtime][f"p{p}_ms"])
    check("T7 pooled percentiles match raw data", ok)
    check("T7 verdict per batch size present", len(s7["per_batch_size"]) == len(CONFIG["comparison"]["batch_sizes"]))
    from scipy import stats as scipy_stats
    res7 = pd.read_csv(RESULTS_DIR / "pytorch_onnx_results.csv")
    ok = True
    for batch_size, entry in s7["per_batch_size"].items():
        pick = lambda rt: res7[(res7.runtime == rt) & (res7.batch_size == int(batch_size))].sort_values("run").p50_ms  # noqa: E731
        mwu = scipy_stats.mannwhitneyu(pick("pytorch"), pick("onnxruntime"), alternative="two-sided", method="exact")
        ok &= close(mwu.pvalue, entry["mann_whitney_exact_p_two_sided"])
    check("T7 Mann-Whitney p-values recomputed from per-run p50", ok)
    ok = True
    for (rt, run), g in raw7[raw7.phase == "measured"].groupby(["runtime", "run"]):
        row = res7[(res7.runtime == rt) & (res7.run == run) & (res7.batch_size == 1)].iloc[0]
        ok &= all(close(np.percentile(g.latency_ms, q), row[f"p{q}_ms"]) for q in (50, 95, 99))
    check("T7 per-run batch-1 percentiles match raw data", ok)

    # Amendment, archive, monitoring, plot freshness
    check("protocol amendment 1 present", (LAB_DIR / "benchmark_protocol_amendment_1.md").exists())
    archive = RESULTS_DIR / "initial_run"
    check("initial run archived (not deleted)", all((archive / name).exists() for name in
          ("latency_measurements.csv", "throughput_results.csv", "thread_scaling_results.csv",
           "pytorch_onnx_raw_latency.csv", "energy_carbon_results.json")))
    check("incomplete Task 7 attempt archived",
          (archive / "task7_attempt1_incomplete" / "pytorch_onnx_raw_latency.csv").exists())
    for name in ("task2_latency", "task3_throughput", "task4_threads", "task5_roofline",
                 "task6_inference", "task6_training", "task7_pytorch_vs_onnx"):
        path = RESULTS_DIR / "monitor" / f"{name}.csv"
        check(f"clock log {name}", path.exists() and len(pd.read_csv(path)) > 0)
    newest_data = max(f.stat().st_mtime for f in RESULTS_DIR.glob("*.csv"))
    stale = [name for name in plots if (LAB_DIR / "plots" / name).stat().st_mtime < newest_data]
    check("all plots generated after the final measurements", not stale, stale)

    # Report coverage
    report = (LAB_DIR / "report.md").read_text(encoding="utf-8").lower()
    for heading in ["introduction", "objectives", "hardware and software environment", "benchmark protocol",
                    "task 1", "task 2", "task 3", "task 4", "task 5", "task 6", "task 7", "limitations",
                    "amendment", "initial run",
                    "conclusion"]:
        check(f"report covers: {heading}", heading in report)
    check("no co-author trailers in Lab 9 docs",
          not any("co-authored-by" in (LAB_DIR / name).read_text(encoding="utf-8").lower()
                  for name in ("README.md", "report.md", "benchmark_protocol.md")))

    # Hygiene and Git state
    large = [str(p.relative_to(LAB_DIR)) for p in LAB_DIR.rglob("*")
             if p.is_file() and "__pycache__" not in p.parts and p.stat().st_size > 5 * 2 ** 20]
    check("no files > 5 MB in lab09", not large, large)
    check("no dataset copies in lab09", not any(LAB_DIR.rglob("*ubyte*")))
    changed = git("status", "--porcelain", "--", "lab04", "lab06", "lab07", "lab08")
    check("Labs 4, 6, 7, 8 unmodified", changed == "", changed or "clean")
    check("nothing staged", git("diff", "--cached", "--name-only") == "")
    check("no new commit (HEAD is the Lab 8 commit)", git("log", "-1", "--format=%s").startswith("Complete Machine Learning Lab 8"),
          git("log", "-1", "--format=%h %s"))

    save_json(checks, "verification_report.json")
    failed = [c for c in checks if not c["passed"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
