"""
Task 3C - regression test on a fixed set of 1,000 Fashion-MNIST test images.

Threshold = Lab 8 accuracy of the deployed model - 0.02 = 0.906 - 0.02 = 0.886.
The images (seed-42 selection, raw uint8 pixels, true labels) are stored in
tests/fixtures/regression_1000.npz, so CI needs neither the dataset nor a network.
Every image goes through the full service path: client-side normalization ->
POST /predict -> validation -> model -> JSON response.

Results are written to results/regression_results.json.

Run it alone with:  python -m pytest -m regression

LAB10_REGRESSION_THRESHOLD (environment variable, local use only) can RAISE the
threshold to check that the test really fails when accuracy is too low; an
overridden run is recorded in a separate file and never replaces the real
result. CI does not use it (the CI failure demo is a separate, labelled step).
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.preprocessing import normalize_pixels
from app.settings import CONFIG, lab_path

ROOT = Path(__file__).resolve().parents[2]
LAB8_ACCURACY = CONFIG["regression"]["lab8_accuracy"]
THRESHOLD = round(LAB8_ACCURACY - CONFIG["regression"]["margin"], 4)


@pytest.mark.regression
def test_lab8_accuracy_matches_lab8_results():
    """The configured Lab 8 accuracy is the recorded one (checked when the repository copy is present)."""
    table_path = ROOT / "lab08" / "results" / "final_comparison.csv"
    if table_path.exists():
        recorded = float(pd.read_csv(table_path).set_index("variant").loc["Baseline", "test_accuracy"])
        assert recorded == LAB8_ACCURACY
    assert THRESHOLD == 0.886


@pytest.mark.regression
def test_fixture_is_fixed_and_complete(regression_data):
    assert regression_data["images_uint8"].shape == (1000, 28, 28)
    assert regression_data["images_uint8"].dtype == np.uint8
    assert len(np.unique(regression_data["indices"])) == 1000
    assert set(np.unique(regression_data["labels"])) == set(range(10))


@pytest.mark.regression
def test_regression_accuracy_on_fixed_1000_images(client, regression_data):
    override = os.environ.get("LAB10_REGRESSION_THRESHOLD")
    threshold = float(override) if override else THRESHOLD

    predictions = []
    for pixels in regression_data["images_uint8"]:
        response = client.post("/predict", json={"image": normalize_pixels(pixels).tolist()})
        assert response.status_code == 200
        predictions.append(response.json()["predicted_class"])
    predictions = np.array(predictions)
    labels = regression_data["labels"]
    correct = int((predictions == labels).sum())
    accuracy = correct / len(labels)
    per_class = {int(c): float((predictions[labels == c] == c).mean()) for c in range(10)}

    output = {
        "test": "regression on fixed 1,000 Fashion-MNIST test images (seed 42) through POST /predict",
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "lab8_model_accuracy": LAB8_ACCURACY,
        "margin": CONFIG["regression"]["margin"],
        "required_threshold": THRESHOLD,
        "threshold_used": threshold,
        "threshold_overridden": bool(override),
        "num_images": int(len(labels)),
        "correct": correct,
        "incorrect": int(len(labels) - correct),
        "accuracy": accuracy,
        "passed": accuracy >= threshold,
        "per_class_accuracy": per_class,
        "fixture_indices_first10": regression_data["indices"][:10].tolist(),
    }
    results = lab_path("results")
    results.mkdir(exist_ok=True)
    # a deliberately raised threshold (CI failure demo) never overwrites the real result
    name = "regression_results_threshold_override.json" if override else "regression_results.json"
    (results / name).write_text(json.dumps(output, indent=4), encoding="utf-8")

    assert accuracy >= threshold, f"accuracy {accuracy:.4f} below threshold {threshold:.4f}"
