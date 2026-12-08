"""Task 6 - tests for drift detection and the retraining policy."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.preprocessing import normalize_pixels
from monitoring.drift import check_drift, load_reference, psi, run_check
from monitoring.retraining_policy import evaluate_policy


@pytest.fixture(scope="module")
def reference():
    return load_reference()


def test_reference_from_training_data(reference):
    assert len(reference["mean"]) == len(reference["std"]) == 5000


def test_psi_identical_distribution_is_small(reference):
    assert psi(reference["mean"], reference["mean"]) < 0.01


def test_psi_shifted_distribution_is_large(reference):
    assert psi(reference["mean"], reference["mean"] + 0.5) > 0.2


def test_no_alert_on_clean_test_images(reference, regression_data):
    images = normalize_pixels(regression_data["images_uint8"][:500])
    result = check_drift(reference, {"mean": images.mean(axis=(1, 2)), "std": images.std(axis=(1, 2))})
    assert result["alert"] is False, result["reasons"]


def test_alert_on_brightened_images(reference, regression_data):
    shifted = normalize_pixels(np.clip(regression_data["images_uint8"][:500].astype(np.float32) + 40, 0, 255))
    result = check_drift(reference, {"mean": shifted.mean(axis=(1, 2)), "std": shifted.std(axis=(1, 2))})
    assert result["alert"] is True
    assert any("KS" in reason for reason in result["reasons"])


def test_drift_check_reads_request_log(tmp_path, regression_data, reference):
    log, alerts = tmp_path / "requests.jsonl", tmp_path / "alerts.jsonl"
    with TestClient(create_app(log_path=log)) as client:
        for pixels in regression_data["images_uint8"][:100]:
            shifted = np.clip(pixels.astype(np.float32) + 60, 0, 255)
            client.post("/predict", json={"image": normalize_pixels(shifted).tolist()})
    result = run_check(log, alerts, reference=reference, window=100)
    assert result["alert"] is True and result["window"] == 100
    assert alerts.read_text().count('"level":"ALERT"') == 1


def test_policy_three_consecutive_drift_days_trigger():
    days = [{"date": f"2026-12-0{d}", "drift_alert": alert, "accuracy": None}
            for d, alert in zip(range(1, 6), [False, True, True, True, False])]
    decision = evaluate_policy(days)
    assert decision["retrain"] is True and decision["triggered_on"] == "2026-12-04"


def test_policy_interrupted_streak_does_not_trigger():
    days = [{"date": f"2026-12-0{d}", "drift_alert": alert, "accuracy": None}
            for d, alert in zip(range(1, 6), [True, True, False, True, True])]
    assert evaluate_policy(days)["retrain"] is False


def test_policy_missing_day_resets_streak():
    days = [{"date": "2026-12-01", "drift_alert": True}, {"date": "2026-12-02", "drift_alert": True},
            {"date": "2026-12-04", "drift_alert": True}]
    assert evaluate_policy(days)["retrain"] is False


def test_policy_accuracy_drop_over_5_points_triggers():
    decision = evaluate_policy([{"date": "2026-12-01", "drift_alert": False, "accuracy": 0.85}])
    assert decision["retrain"] is True and "below the reference" in decision["reason"]


def test_policy_accuracy_drop_within_5_points_does_not_trigger():
    assert evaluate_policy([{"date": "2026-12-01", "drift_alert": False, "accuracy": 0.86}])["retrain"] is False
