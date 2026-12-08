"""
Lab 10 - Task 6: drift simulation with real request logging and alerting.

Five simulated days of traffic go through the real service (FastAPI app,
in-process TestClient), so every request is written to logs/requests.jsonl:
    day 1-2 : 500 normal Fashion-MNIST test images each
    day 3-5 : the same kind of images, 40 grey levels brighter (clipped to
              0-255), i.e. a plausible camera/lighting change. The shifted
              images are still valid inputs, so the API accepts them - only
              monitoring can notice the change.
After each day the drift monitor compares the last 500 logged requests with
the training reference (KS test and PSI on per-image mean and std) and appends
an OK or ALERT line to logs/alerts.jsonl. The retraining policy is then
evaluated on the daily results (labels are known here, so daily accuracy is
also reported, standing in for labelled feedback).

Note: log timestamps are real (the simulation runs in seconds); the "day"
labels are simulated calendar dates.

A sweep of shift sizes (0-60 grey levels) shows where the alert starts.
Outputs: logs/requests.jsonl, logs/alerts.jsonl, results/drift_simulation.json
"""

import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from app.main import create_app  # noqa: E402
from app.preprocessing import normalize_pixels  # noqa: E402
from app.settings import CONFIG, lab_path  # noqa: E402
from monitoring.drift import check_drift, load_reference, run_check  # noqa: E402
from monitoring.retraining_policy import evaluate_policy  # noqa: E402

SHIFT = 40          # grey levels added on drifted days
PER_DAY = 500
DAYS = [(1, 0), (2, 0), (3, SHIFT), (4, SHIFT), (5, SHIFT)]   # (day, shift)
START_DATE = date(2026, 12, 1)


def shifted(pixels, amount):
    return np.clip(pixels.astype(np.float32) + amount, 0, 255)


def main():
    log_path = lab_path(CONFIG["logging"]["requests_file"])
    alerts_path = lab_path(CONFIG["monitoring"]["alerts_file"])
    for path in (log_path, alerts_path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)

    data = np.load(lab_path(CONFIG["regression"]["fixture"]))
    images, labels = data["images_uint8"], data["labels"]
    reference = load_reference()
    daily = []

    with TestClient(create_app(log_path=log_path)) as client:
        for day, amount in DAYS:
            # alternate halves of the fixture so consecutive days use different images
            subset = slice(0, PER_DAY) if day % 2 else slice(PER_DAY, 2 * PER_DAY)
            correct = 0
            for pixels, label in zip(images[subset], labels[subset]):
                body = {"image": normalize_pixels(shifted(pixels, amount)).tolist()}
                response = client.post("/predict", json=body)
                response.raise_for_status()
                correct += int(response.json()["predicted_class"] == int(label))
            day_date = (START_DATE + timedelta(days=day - 1)).isoformat()
            result = run_check(log_path, alerts_path, reference=reference, window=PER_DAY,
                               label=f"day {day} ({day_date}), input shift +{amount} grey levels")
            accuracy = correct / PER_DAY
            daily.append({"date": day_date, "day": day, "shift_grey_levels": amount,
                          "drift_alert": result["alert"], "accuracy": accuracy,
                          "ks_p_mean": result["features"]["mean"]["ks_p_value"],
                          "ks_p_std": result["features"]["std"]["ks_p_value"],
                          "psi_mean": result["features"]["mean"]["psi"],
                          "psi_std": result["features"]["std"]["psi"], "reasons": result["reasons"]})
            print(f"day {day} shift +{amount:2d}: {result['level']:5s} accuracy {accuracy:.3f} | "
                  f"KS p(mean) {daily[-1]['ks_p_mean']:.2e} PSI(mean) {daily[-1]['psi_mean']:.3f} | "
                  f"KS p(std) {daily[-1]['ks_p_std']:.2e} PSI(std) {daily[-1]['psi_std']:.3f}")

    policy = evaluate_policy([{k: d[k] for k in ("date", "drift_alert", "accuracy")} for d in daily])
    print(f"retraining decision: {policy['retrain']} on {policy['triggered_on']} - {policy['reason']}")
    # The policy is "drift streak OR accuracy drop"; evaluate the drift rule alone as well, so that
    # both trigger conditions are demonstrated (labels are often unavailable in production).
    drift_only = evaluate_policy([{"date": d["date"], "drift_alert": d["drift_alert"], "accuracy": None} for d in daily])
    print(f"drift rule alone: {drift_only['retrain']} on {drift_only['triggered_on']} - {drift_only['reason']}")

    sweep = []
    for amount in (0, 5, 10, 20, 30, 40, 60):
        batch = normalize_pixels(shifted(images[:PER_DAY], amount))
        result = check_drift(reference, {"mean": batch.mean(axis=(1, 2)), "std": batch.std(axis=(1, 2))})
        sweep.append({"shift_grey_levels": amount, "alert": result["alert"],
                      "ks_p_mean": result["features"]["mean"]["ks_p_value"], "psi_mean": result["features"]["mean"]["psi"],
                      "ks_p_std": result["features"]["std"]["ks_p_value"], "psi_std": result["features"]["std"]["psi"]})

    output = {
        "task": "Task 6 - drift simulation",
        "reference": "per-image mean/std of 5,000 random training images (monitoring/reference_stats.npz)",
        "window_requests": PER_DAY,
        "alert_rule": f"KS p < {CONFIG['monitoring']['ks_p_threshold']} or PSI > {CONFIG['monitoring']['psi_threshold']} on either feature",
        "simulated_shift": f"+{SHIFT} grey levels (of 255) on days 3-5, clipped to 0-255",
        "daily": daily,
        "retraining_decision": {k: policy[k] for k in ("retrain", "triggered_on", "reason")},
        "retraining_decision_drift_rule_only": {k: drift_only[k] for k in ("retrain", "triggered_on", "reason")},
        "shift_sweep_first_500_fixture_images": sweep,
        "logs": {"requests": "lab10/logs/requests.jsonl", "alerts": "lab10/logs/alerts.jsonl"},
        "requests_logged": sum(1 for _ in open(log_path, encoding="utf-8")),
    }
    (LAB_DIR / "results").mkdir(exist_ok=True)
    (LAB_DIR / "results" / "drift_simulation.json").write_text(json.dumps(output, indent=4), encoding="utf-8")
    print("Saved: lab10/results/drift_simulation.json, lab10/logs/requests.jsonl, lab10/logs/alerts.jsonl")


if __name__ == "__main__":
    main()
