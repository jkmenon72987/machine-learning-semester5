"""
Lab 10 - Task 4: Locust load test for POST /predict.

Each simulated user sends valid prediction requests back-to-back (no think
time), so the number of users equals the number of concurrent in-flight
requests (closed-loop load). Payloads are 200 real Fashion-MNIST test images
from the regression fixture, normalized exactly like the training pipeline and
serialized to JSON once at start-up, so the client spends no time preparing data.

Run through scripts/run_load_tests.py (starts the server, runs 1/10/50/100 users).
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from app.preprocessing import normalize_pixels  # noqa: E402
from app.settings import CONFIG  # noqa: E402

_DATA = np.load(LAB_DIR / CONFIG["regression"]["fixture"])
PAYLOADS = [json.dumps({"image": normalize_pixels(pixels).tolist()}).encode("utf-8")
            for pixels in _DATA["images_uint8"][:200]]
HEADERS = {"Content-Type": "application/json"}


class PredictUser(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.rng = random.Random(42)

    @task
    def predict(self):
        payload = PAYLOADS[self.rng.randrange(len(PAYLOADS))]
        with self.client.post("/predict", data=payload, headers=HEADERS, name="POST /predict",
                              catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code}")
            elif len(response.json().get("probabilities", [])) != 10:
                response.failure("response without 10 probabilities")
            else:
                response.success()
