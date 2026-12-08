"""Task 3B - API tests with FastAPI TestClient (no network: requests go to the in-process app)."""

import json
import re

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import create_app
from app.model import CLASS_NAMES, load_model, predict_proba
from app.preprocessing import MAX_VALUE, to_tensor, validate_image
from app.request_logger import read_log
from app.settings import MODEL_PATH


def post_raw(client, text):
    return client.post("/predict", content=text, headers={"content-type": "application/json"})


# ---------------------------------------------------------------- /health
def test_health_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body == {"status": "ok", "model_loaded": True, "ready": True,
                    "model_name": "fashion-mnist-oversized-cnn", "model_version": "1.0.0"}


def test_health_exposes_no_local_paths(client):
    text = client.get("/health").text
    assert ".pth" not in text and "\\" not in text and "/Users" not in text


# ---------------------------------------------------------------- valid /predict
def test_predict_valid_image(client, valid_image):
    response = client.post("/predict", json={"image": valid_image})
    assert response.status_code == 200
    body = response.json()
    probabilities = np.array(body["probabilities"])
    assert probabilities.shape == (10,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-5)
    assert body["predicted_class"] == int(probabilities.argmax())
    assert body["confidence"] == pytest.approx(probabilities.max())
    assert body["predicted_label"] == CLASS_NAMES[body["predicted_class"]]
    assert body["model_version"] == "1.0.0" and len(body["request_id"]) == 32


def test_predict_matches_direct_model_inference(client, valid_image):
    expected = predict_proba(load_model(MODEL_PATH), to_tensor(validate_image(valid_image)))[0].numpy()
    body = client.post("/predict", json={"image": valid_image}).json()
    assert np.abs(np.array(body["probabilities"]) - expected).max() < 1e-6


def test_predict_accepts_integer_values(client):
    assert client.post("/predict", json={"image": [[0] * 28] * 28}).status_code == 200


# ---------------------------------------------------------------- invalid /predict -> 400
@pytest.mark.parametrize("payload, fragment", [
    ({"image": [[0.0] * 28] * 27}, "28 rows"),
    ({"image": [[0.0] * 27] * 28}, "28 values"),
    ({"image": [0.0] * 784}, "28 x 28"),
    ({"image": [[[0.0]] * 28] * 28}, "28 x 28"),
    ({}, "missing required field"),
    ({"img": [[0.0] * 28] * 28}, "missing required field"),
    ({"image": None}, "28 x 28"),
    ({"image": "not an image"}, "28 x 28"),
    ({"image": [["0.5"] * 28] * 28}, "strings"),
    ({"image": [[True] * 28] * 28}, "booleans"),
    ({"image": [[MAX_VALUE + 1.0] * 28] * 28}, "normalized pixels"),
    ({"image": [[255] * 28] * 28}, "normalized pixels"),
    ({"image": [[-1.0] * 28] * 28}, "normalized pixels"),
])
def test_invalid_payloads_return_400(client, payload, fragment):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert fragment in response.json()["detail"]


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_values_return_400(client, valid_image, token):
    # Standard JSON has no NaN/Infinity, but Python-style clients can send these tokens.
    text = re.sub(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", token, json.dumps({"image": valid_image}), count=1)
    assert token in text
    response = post_raw(client, text)
    assert response.status_code == 400
    assert "NaN or infinite" in response.json()["detail"]


@pytest.mark.parametrize("body", ["{not json", '{"image": [[0.1, 0.2]', "", "[1, 2, 3]"])
def test_malformed_json_returns_400(client, body):
    response = post_raw(client, body)
    assert response.status_code == 400
    assert response.json()["detail"]


def test_wrong_method_is_rejected(client):
    assert client.get("/predict").status_code == 405


# ---------------------------------------------------------------- model lifecycle
def test_model_loaded_once_for_many_requests(monkeypatch, log_path, valid_image):
    calls = []

    def counting_loader(*args, **kwargs):
        calls.append(1)
        return load_model(*args, **kwargs)

    monkeypatch.setattr(main_module, "load_model", counting_loader)
    with TestClient(create_app(log_path=log_path)) as test_client:
        for _ in range(5):
            assert test_client.post("/predict", json={"image": valid_image}).status_code == 200
    assert len(calls) == 1


def test_model_loading_failure_reported(tmp_path, valid_image):
    with TestClient(create_app(model_path=tmp_path / "missing.pth", log_path=tmp_path / "log.jsonl")) as test_client:
        health = test_client.get("/health")
        assert health.status_code == 503
        assert health.json()["status"] == "unavailable" and health.json()["model_loaded"] is False
        response = test_client.post("/predict", json={"image": valid_image})
        assert response.status_code == 503 and response.json()["detail"] == "model not loaded"


# ---------------------------------------------------------------- logging + docs
def test_every_request_is_logged(client, log_path, valid_image):
    client.post("/predict", json={"image": valid_image})
    client.post("/predict", json={"image": [[0.0] * 28] * 27})
    post_raw(client, "{broken")
    records = read_log(log_path)
    assert [r["status"] for r in records] == [200, 400, 400]
    ok = records[0]
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms", "input_mean", "input_std"):
        assert ok[key] is not None
    assert len(ok["input_hash"]) == 64 and ok["latency_ms"] > 0
    assert records[1]["error"] and records[1]["prediction"] is None


def test_openapi_and_docs_available(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict"} <= set(schema["paths"])
    assert "400" in schema["paths"]["/predict"]["post"]["responses"]
