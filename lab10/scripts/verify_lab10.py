"""
Lab 10 - final verification of all deliverables.

Re-derives key numbers from raw files instead of trusting summaries, checks
that every required artifact exists and that plots open. Writes
results/verification_report.json and exits non-zero on any failure.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.image as mpimg
import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
RESULTS = LAB_DIR / "results"
checks = []


def check(name, condition, detail=""):
    checks.append({"check": name, "passed": bool(condition), "detail": str(detail)})
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main():
    config = yaml.safe_load((LAB_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))

    # Task 1
    card = json.loads((LAB_DIR / "model" / "model_card.json").read_text(encoding="utf-8"))
    artifact = LAB_DIR / config["model"]["artifact"]
    check("T1 model artifact present", artifact.exists(), f"{artifact.stat().st_size / 2**20:.2f} MB")
    check("T1 artifact SHA-256 = model card = source checkpoint",
          hashlib.sha256(artifact.read_bytes()).hexdigest() == card["artifact_sha256"] == card["provenance"]["source_sha256"])
    check("T1 input schema 28x28 float32 normalized", card["input_schema"]["shape"] == [28, 28]
          and card["input_schema"]["dtype"] == "float32" and "Normalize" in card["input_schema"]["normalization"])
    check("T1 output schema 10 class probabilities", len(card["output_schema"]["class_names"]) == 10)
    selection = load("model_selection.json")
    check("T1 all candidates reproduce Lab 8 accuracy", all(c["matches_lab8"] for c in selection["candidates"]),
          f"{len(selection['candidates'])} candidates")
    check("T1 reproduced accuracy of deployed model = Lab 8", card["metrics"]["reproduced_test_accuracy_10000"]
          == card["metrics"]["lab8_recorded_test_accuracy"] == 0.906)

    # Task 2 + 3: tests (local CI reproduction)
    ci = load("ci_local/summary.json")
    runs = {r["run"]: r for r in ci["runs"]}
    check("T3 full test suite passes", runs["run1_normal"]["job_status"] == "success", runs["run1_normal"]["pytest"])
    check("T3 regression test runs on its own (-m regression)", runs["run3_regression_only"]["job_status"] == "success",
          runs["run3_regression_only"]["pytest"])
    check("T3 tests pass from a clean copy of lab10 only", runs["run4_clean_copy"]["job_status"] == "success",
          runs["run4_clean_copy"]["pytest"])
    check("T3 no permanently failing test", all(r["counts"]["failures"] == 0 and r["counts"]["errors"] == 0
                                                for r in ci["runs"]))
    regression = load("regression_results.json")
    check("T3 regression threshold = Lab 8 accuracy - 0.02", regression["required_threshold"] == 0.886
          and not regression["threshold_overridden"])
    check("T3 regression counts consistent", regression["correct"] + regression["incorrect"] == 1000
          and abs(regression["accuracy"] - regression["correct"] / 1000) < 1e-12)
    check("T3 regression passes", regression["accuracy"] >= regression["required_threshold"],
          f"{regression['correct']}/1000 = {regression['accuracy']:.4f}")
    junit = (RESULTS / "ci_local" / "run1_normal.xml").read_text(encoding="utf-8")
    check("T3 preprocessing, API, model, regression, monitoring tests all ran",
          all(name in junit for name in ("test_preprocessing", "test_api", "test_model", "test_regression",
                                         "test_monitoring")))

    # Task 4
    summary = load("load_test_summary.json")
    levels = {r["users"]: r for r in summary["levels"]}
    check("T4 concurrency levels 1, 10, 50, 100", sorted(levels) == [1, 10, 50, 100])
    ok = True
    for users, row in levels.items():
        with open(RESULTS / "loadtest" / f"locust_u{users}_stats.csv", newline="", encoding="utf-8") as file:
            raw = next(r for r in csv.DictReader(file) if r["Name"] == "POST /predict")
        ok &= (float(raw["50%"]), float(raw["95%"]), float(raw["99%"]), int(raw["Request Count"])) == \
              (row["p50_ms"], row["p95_ms"], row["p99_ms"], row["requests"])
    check("T4 summary p50/p95/p99/requests match raw Locust CSVs", ok)
    check("T4 all levels have requests and recorded failures",
          all(r["requests"] > 0 and r["failure_percent"] is not None for r in levels.values()))
    offline = load("offline_benchmark.json")
    check("T4 offline comparison includes Lab 9 numbers", offline["lab9_offline_model_latency"].get("p50_ms") is not None)

    # Task 5
    static = ci["static_checks"]
    check("T5 workflow YAML valid, triggers push + workflow_dispatch",
          static["yaml_valid"] and static["triggers"] == ["push", "workflow_dispatch"] and static["push_unfiltered"])
    check("T5 manual boolean input simulate_failure (default false)",
          static["manual_input"] == {"name": "simulate_failure", "type": "boolean", "default": False})
    check("T5 Python 3.11, dependency install, pytest step",
          static["python_version"] == "3.11" and "requirements-ci.txt" in " ".join(static["install_command"])
          and "pytest" in static["test_command"])
    check("T5 failure step only for manual simulate_failure=true, after the tests",
          static["failure_step_after_tests"] and static["failure_step_runs_for"] == {
              "push": False, "manual, simulate_failure=false": False, "manual, simulate_failure=true": True})
    check("T5 local runs: normal path passes, simulate_failure path fails as designed", ci["all_as_expected"]
          and runs["run2_simulate_failure"]["pytest_exit_code"] == 0 and runs["run2_simulate_failure"]["demo_step_exit_code"] == 1)
    check("T5 local CI verification report written", (RESULTS / "ci_local" / "ci_verification_report.md").exists())

    # Task 6
    requests_log = jsonl(LAB_DIR / config["logging"]["requests_file"])
    fields = ("time", "input_hash", "prediction", "confidence", "latency_ms")
    check("T6 every request logged with required fields",
          len(requests_log) == 2500 and all(all(r.get(f) is not None for f in fields) for r in requests_log),
          f"{len(requests_log)} records")
    alerts = jsonl(LAB_DIR / config["monitoring"]["alerts_file"])
    levels_seen = [a["level"] for a in alerts]
    check("T6 drift alert demonstrated in logs", levels_seen == ["OK", "OK", "ALERT", "ALERT", "ALERT"], levels_seen)
    check("T6 alert rule thresholds as specified", all(a["thresholds"] == {"ks_p": 0.01, "psi": 0.2} for a in alerts))
    drift = load("drift_simulation.json")
    check("T6 retraining policy triggered (accuracy drop > 5 pp on day 4)",
          drift["retraining_decision"]["retrain"] and drift["retraining_decision"]["triggered_on"] == "2026-12-04")
    check("T6 drift rule alone triggers after 3 consecutive alert days (day 5)",
          drift["retraining_decision_drift_rule_only"]["retrain"]
          and drift["retraining_decision_drift_rule_only"]["triggered_on"] == "2026-12-05")
    report = (LAB_DIR / "report.md").read_text(encoding="utf-8").lower()
    check("T6 retraining policy and two technical-debt sources documented",
          "retraining" in report and "technical debt" in report)

    # Documents, plots, hygiene
    for name in ("README.md", "report.md", "Dockerfile", "requirements-ci.txt"):
        check(f"exists {name}", (LAB_DIR / name).exists())
    for name in ("load_test_latency.png", "load_test_throughput.png", "latency_breakdown.png", "drift_monitoring.png"):
        image = mpimg.imread(LAB_DIR / "plots" / name)
        check(f"plot opens {name}", image.ndim == 3 and image.shape[0] > 200, image.shape)
    for heading in ("task 1", "task 2", "task 3", "task 4", "task 5", "task 6", "task 7", "limitations", "conclusion"):
        check(f"report covers {heading}", heading in report)
    large = [str(p.relative_to(LAB_DIR)) for p in LAB_DIR.rglob("*") if p.is_file() and p.stat().st_size > 5 * 2**20]
    check("no files larger than 5 MB in lab10", not large, large)

    (RESULTS / "verification_report.json").write_text(json.dumps(checks, indent=4), encoding="utf-8")
    failed = [c for c in checks if not c["passed"]]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
