"""
Lab 10 - Task 5: local verification of the GitHub Actions workflow.

A real GitHub Actions run needs the workflow pushed to the repository; this
script provides the local evidence that can be produced without Git:

  Static checks of .github/workflows/tests.yml
    * valid YAML; triggers = push + workflow_dispatch; boolean input
      simulate_failure (default false); Python 3.11; dependency step; pytest step
    * the failure step comes AFTER the test step and its condition is true only
      for workflow_dispatch with simulate_failure = true (evaluated for the three
      possible cases: push, manual false, manual true)

  Local runs of the workflow's own commands (working directory lab10/)
    run1  normal path          : python -m pytest -v               -> expected PASS
    run2  simulate_failure=true: pytest, then scripts/ci_failure_demo.py -> expected FAIL
                                 (tests pass, the labelled demo step fails)
    run3  regression only      : python -m pytest -m regression    -> expected PASS
    run4  clean copy of lab10/ alone (no other labs, no data/ folder) -> expected PASS

Outputs: results/ci_local/*.txt, *.xml, summary.json, ci_verification_report.md
"""

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from datetime import datetime
from pathlib import Path

import yaml

LAB_DIR = Path(__file__).resolve().parents[1]
OUT = LAB_DIR / "results" / "ci_local"
WORKFLOW = LAB_DIR / ".github" / "workflows" / "tests.yml"
PYTEST = [sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider"]


def static_checks():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True))   # PyYAML (YAML 1.1) reads the key 'on' as True
    steps = workflow["jobs"]["pytest"]["steps"]
    names = [step.get("name", "") for step in steps]
    test_index = next(i for i, s in enumerate(steps) if "pytest" in str(s.get("run", "")))
    demo_index = next(i for i, s in enumerate(steps) if "ci_failure_demo.py" in str(s.get("run", "")))
    condition = steps[demo_index]["if"]
    setup = next(s for s in steps if "setup-python" in str(s.get("uses", "")))
    install = next(s for s in steps if "requirements-ci.txt" in str(s.get("run", "")))
    simulate = on["workflow_dispatch"]["inputs"]["simulate_failure"]

    def demo_runs(event, simulate_failure):
        # The condition is "github.event_name == 'workflow_dispatch' && inputs.simulate_failure";
        # on a push the inputs context is empty, so inputs.simulate_failure is falsy.
        expected = "${{ github.event_name == 'workflow_dispatch' && inputs.simulate_failure }}"
        assert condition.strip() == expected, condition
        return event == "workflow_dispatch" and bool(simulate_failure)

    cases = {"push": demo_runs("push", None),
             "manual, simulate_failure=false": demo_runs("workflow_dispatch", False),
             "manual, simulate_failure=true": demo_runs("workflow_dispatch", True)}
    return {
        "workflow_file": "lab10/.github/workflows/tests.yml",
        "yaml_valid": True,
        "workflow_name": workflow["name"],
        "triggers": sorted(on.keys()),
        "push_unfiltered": on["push"] in (None, {}),
        "manual_input": {"name": "simulate_failure", "type": simulate["type"], "default": simulate["default"]},
        "runner": workflow["jobs"]["pytest"]["runs-on"],
        "python_version": setup["with"]["python-version"],
        "install_command": install["run"].strip().splitlines(),
        "test_command": steps[test_index]["run"],
        "working_directory": workflow["jobs"]["pytest"]["defaults"]["run"]["working-directory"],
        "step_order": names,
        "failure_step_after_tests": demo_index > test_index,
        "failure_step_condition": condition,
        "failure_step_runs_for": cases,
        "push_can_fail_intentionally": cases["push"],
    }


def junit_counts(path):
    root = ElementTree.parse(path).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    return {key: int(suite.get(key, 0)) for key in ("tests", "failures", "errors", "skipped")}


def run_pytest(name, cwd, extra_args=()):
    junit = OUT / f"{name}.xml"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("LAB10_REGRESSION_THRESHOLD", None)
    result = subprocess.run(PYTEST + list(extra_args) + [f"--junitxml={junit}"], cwd=cwd, env=env,
                            capture_output=True, text=True)
    (OUT / f"{name}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    summary = [line for line in result.stdout.splitlines() if " passed" in line or " failed" in line][-1]
    return result.returncode, summary.strip("= "), junit_counts(junit)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    static = static_checks()
    runs = []

    code, line, counts = run_pytest("run1_normal", LAB_DIR)
    runs.append({"run": "run1_normal", "simulates": "push or manual run with simulate_failure=false",
                 "steps": ["pytest"], "exit_code": code, "job_status": "success" if code == 0 else "failure",
                 "expected": "success", "pytest": line, "counts": counts})

    code, line, counts = run_pytest("run2_simulate_failure_tests", LAB_DIR)
    demo = subprocess.run([sys.executable, "scripts/ci_failure_demo.py"], cwd=LAB_DIR, capture_output=True, text=True)
    (OUT / "run2_simulate_failure_demo_step.txt").write_text(demo.stdout + demo.stderr, encoding="utf-8")
    status = "failure" if (code != 0 or demo.returncode != 0) else "success"
    runs.append({"run": "run2_simulate_failure", "simulates": "manual run with simulate_failure=true",
                 "steps": ["pytest", "CI failure demonstration"], "pytest_exit_code": code, "pytest": line,
                 "counts": counts, "demo_step_exit_code": demo.returncode,
                 "demo_step_message": demo.stdout.strip().splitlines()[0] if demo.stdout else "",
                 "job_status": status, "expected": "failure (tests pass, demo step fails)"})

    code, line, counts = run_pytest("run3_regression_only", LAB_DIR, ["-m", "regression"])
    runs.append({"run": "run3_regression_only", "simulates": "python -m pytest -m regression",
                 "exit_code": code, "job_status": "success" if code == 0 else "failure", "expected": "success",
                 "pytest": line, "counts": counts})

    with tempfile.TemporaryDirectory() as temp:
        copy = Path(temp) / "lab10"
        shutil.copytree(LAB_DIR, copy, ignore=shutil.ignore_patterns("results", "logs", "plots", "__pycache__",
                                                                      ".pytest_cache"))
        (copy / "results").mkdir()
        code, line, counts = run_pytest("run4_clean_copy", copy)
    runs.append({"run": "run4_clean_copy", "simulates": "fresh checkout containing only lab10/",
                 "exit_code": code, "job_status": "success" if code == 0 else "failure", "expected": "success",
                 "pytest": line, "counts": counts})

    expectations = {"run1_normal": "success", "run2_simulate_failure": "failure",
                    "run3_regression_only": "success", "run4_clean_copy": "success"}
    for run in runs:
        run["as_expected"] = run["job_status"] == expectations[run["run"]]
    summary = {
        "task": "Task 5 - local verification of the GitHub Actions workflow",
        "verified_at": datetime.now().isoformat(timespec="seconds"),
        "local_environment": {"os": platform.platform(), "python": platform.python_version()},
        "static_checks": static,
        "runs": runs,
        "all_as_expected": all(r["as_expected"] for r in runs) and static["failure_step_after_tests"]
                           and not static["push_can_fail_intentionally"],
        "remote_github_runs": "not executed - requires pushing the repository (left to the student)",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
    write_markdown(summary)
    for run in runs:
        print(f"{run['run']:24s} -> {run['job_status']:7s} (expected {run['expected']}) | {run['pytest']}")
    print(f"static: triggers {static['triggers']}, failure step runs for {static['failure_step_runs_for']}")
    print(f"all as expected: {summary['all_as_expected']}")


def write_markdown(summary):
    s = summary["static_checks"]
    lines = [
        "# Lab 10 — Local CI verification report",
        "",
        f"Generated by `scripts/run_ci_locally.py` on {summary['verified_at']} "
        f"({summary['local_environment']['os']}, Python {summary['local_environment']['python']}).",
        "These are **local** results. No GitHub Actions run has been executed or observed yet; "
        "that requires pushing the repository.",
        "",
        "## Workflow configuration (parsed from the YAML file)",
        "",
        "| Item | Value |", "|---|---|",
        f"| Workflow file | `{s['workflow_file']}` (activate by copying to `.github/workflows/lab10-tests.yml` at the repository root) |",
        f"| Workflow name | {s['workflow_name']} |",
        f"| Triggers | {', '.join('`' + t + '`' for t in s['triggers'])} (push without branch or path filter: every push) |",
        f"| Manual input | `{s['manual_input']['name']}`, {s['manual_input']['type']}, default `{s['manual_input']['default']}` |",
        f"| Runner | `{s['runner']}` |",
        f"| Python | {s['python_version']} |",
        f"| Working directory | `{s['working_directory']}` |",
        f"| Dependency installation | `{'`; `'.join(s['install_command'])}` (CPU-only PyTorch from the official PyTorch index) |",
        f"| Test command | `{s['test_command']}` |",
        f"| Step order | {' → '.join(s['step_order'])} |",
        f"| Failure-step condition | `{s['failure_step_condition']}` |",
        "",
        "Failure-step condition evaluated for every way the workflow can start:",
        "",
        "| Start | Demo failure step runs? |", "|---|---|",
    ]
    lines += [f"| {case} | {'yes' if value else 'no'} |" for case, value in s["failure_step_runs_for"].items()]
    lines += ["", "## Local runs of the workflow commands", "",
              "| Run | Simulates | Result | Expected | pytest |", "|---|---|---|---|---|"]
    for run in summary["runs"]:
        lines.append(f"| {run['run']} | {run['simulates']} | {run['job_status']} | {run['expected']} | {run['pytest']} |")
    demo = next(r for r in summary["runs"] if r["run"] == "run2_simulate_failure")
    lines += ["", "Output of the demonstration step in run 2 (exit code "
              f"{demo['demo_step_exit_code']}):", "", "```", demo["demo_step_message"], "```", "",
              f"All results as expected: **{summary['all_as_expected']}**.", ""]
    (OUT / "ci_verification_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
