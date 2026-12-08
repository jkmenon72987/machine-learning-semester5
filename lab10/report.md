# Lab 10: Deployment and MLOps — Report

| | |
|---|---|
| Student name | Jishnu Krishna Menon |
| Student ID | 72987 |
| University | Vistula University |
| Course | Bachelor of Engineering in Artificial Intelligence |
| Subject | Machine Learning |
| Laboratory | Lab 10 – Deployment and MLOps |

## 1. Introduction

Training a model is only part of a machine-learning system. To be useful, the model must be served reliably, tested automatically whenever the code changes, measured under realistic load, and monitored in production, because the data it receives can change over time. These are the parts of the MLOps lifecycle described in Reddi, Chapter 13 (§13.3: CI/CD pipelines and monitoring systems).

In this lab the Fashion-MNIST CNN from Labs 7–9 is deployed as a REST service with FastAPI. Around the service I built:
- unit, API and regression tests, run in GitHub Actions;
- a Locust load test, compared with the offline measurements of Lab 9;
- request logging, input-drift detection with alerting, and a retraining policy;
- an analysis of hidden technical debt in the system.

**Environment.**
- **Laptop:** ASUS Vivobook Go E1504FA, AMD Ryzen 5 7520U (4 cores / 8 threads), 15.3 GB RAM, Windows 11, CPU only.
- **Python:** 3.11.8 in the project `.venv`.
- **Packages:** torch 2.3.1+cpu, fastapi 0.111.0, pydantic 2.13.5, uvicorn 0.30.1, pytest 8.2.2, locust 2.28.0, scipy 1.13.1. All were already installed, and nothing was upgraded.

## 2. Task 1 — Final model artifact and schemas

### Candidates (measured, not assumed)

`scripts/select_model.py` loaded every Lab 7/8 candidate into its architecture and measured it on this laptop:
- accuracy on the full 10,000-image test set;
- file size;
- batch-1 latency (4 threads, 10 warm-up + 100 calls).

INT8 models were rebuilt with the Lab 8 fuse/prepare/convert code before loading their state dicts. Every candidate reproduced exactly the accuracy recorded in `lab08/results/final_comparison.csv`.

| Candidate (Lab 8 variant) | Test accuracy (10,000) | File size | Latency p50 (batch 1) | What it needs at serving time |
|---|---|---|---|---|
| **Baseline FP32** (selected) | **90.60%** | 3.88 MB | 1.48 ms | PyTorch only, any CPU |
| Pruned 95% FP32 | 91.03% | 3.88 MB | 1.52 ms | PyTorch only |
| Distilled FP32 | 88.10% | 0.35 MB | 0.79 ms | PyTorch only |
| Static INT8 | 90.77% | 0.99 MB | 1.26 ms | fbgemm engine (x86 only) and Lab 8 quantization code to rebuild the model |
| Pruned + static INT8 | 91.08% | 0.99 MB | 1.24 ms | fbgemm (x86 only) and Lab 8 quantization code |
| Distilled + static INT8 | 88.13% | 0.10 MB | 1.01 ms | fbgemm (x86 only) and Lab 8 quantization code |
| Baseline in ONNX Runtime | 90.60% | 3.88 MB | 0.47 ms | ONNX Runtime; fixed 28×28 input |

### Selection: Baseline FP32 (OversizedCNN)

Reasons:
1. **Reliable deployment.** It is a plain FP32 `state_dict` that loads with the architecture alone, on any CPU (x86 or ARM). The INT8 variants depend on the x86-only fbgemm engine and on re-running Lab 8 quantization code at start-up.
2. **Reproducible predictions.** It is easy to guarantee and test that the deployed copy gives exactly the predictions of the original model (Section 4).
3. **Valid comparison with Lab 9.** It is the model benchmarked offline in Lab 9, so the Task 4 comparison is like-for-like.
4. **Latency is not the bottleneck.** About 1.5 ms per image is small compared with HTTP overhead (Section 5); INT8 would save little end-to-end.
5. **PyTorch is required.** The service had to use PyTorch (`model.eval()`, `torch.inference_mode()`), which rules out ONNX Runtime despite its speed.

**Trade-off:** pruned + static INT8 is 0.48 points more accurate and 4× smaller. It is the candidate for a later, size-constrained edge release.

### Artifact and provenance (`model/model_card.json`)

| Item | Value |
|---|---|
| Deployed file | `lab10/model/fashion_mnist_cnn_fp32.pth` (4,064,630 bytes) |
| Source | `lab07/checkpoints/teacher_baseline.pth` (Lab 7 training: 5 epochs, batch 128, Adam 1e-3, seed 42); Lab 8 variant "Baseline"; benchmarked in Lab 9 |
| Integrity | SHA-256 of the copy = SHA-256 of the source = value in the model card; checked at every start-up |
| Architecture | OversizedCNN: 3× Conv2d+ReLU+MaxPool, AdaptiveAvgPool 4×4, Linear 2048→448→10; 1,015,114 parameters |
| Accuracy | 90.60% recorded in Lab 8, **reproduced: 90.60%** on all 10,000 test images |

### Input schema

JSON `{"image": [[28 numbers] × 28 rows]}`. That is one grayscale image, 28 × 28, converted to float32 and **normalized exactly as in training**: `normalized = (pixel/255 − 0.2860) / 0.3530`.

The service accepts an input only if:
- it has exactly 28 rows of 28 values;
- every value is a number (strings, booleans and null are rejected, not converted);
- every value is finite (no NaN or ±infinity);
- every value lies in the normalized range [−0.81020, 2.02266], with a tolerance of 1e-4.

### Output schema

| Field | Content |
|---|---|
| `probabilities` | 10 softmax probabilities in [0, 1], summing to 1; index = class id |
| `predicted_class` | argmax, 0–9 |
| `predicted_label` | class name: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot |
| `confidence` | probability of the predicted class |
| `request_id`, `model_version` | identifiers |

## 3. Task 2 — FastAPI REST service

Code is in `app/`. Run it with `python -m uvicorn app.main:app --port 8010` from `lab10/`.

- **Model loaded once.**
  - A FastAPI *lifespan* handler loads the model when the application starts, verifies its checksum, calls `eval()` and stores it in `app.state`.
  - Requests never reload it; the test `test_model_loaded_once_for_many_requests` counts loader calls across 5 requests and finds exactly 1.
  - Inference runs inside `torch.inference_mode()`.
- **Loading errors.** If the artifact is missing, corrupted, incompatible or has the wrong checksum, the service still starts, but it never serves a broken model:
  - `GET /health` returns **503** with `status: "unavailable"`;
  - `POST /predict` returns **503 "model not loaded"**.
- **`GET /health`** returns `status`, `model_loaded`, `ready`, `model_name` and `model_version`. It exposes no file paths or other internal details.
- **`POST /predict`** validates the request, converts the image to a `[1, 1, 28, 28]` float32 tensor and runs the model. It returns the 10 probabilities, the predicted class and label, and the confidence.
- **Clear HTTP 400 errors.** FastAPI normally returns 422 for invalid bodies; a custom handler turns these into 400 responses with a readable `detail`, and the echoed input is removed. Examples (all verified by tests):

| Invalid input | Response (HTTP 400, `detail`) |
|---|---|
| 27 rows | `'image' must have 28 rows, got 27` |
| a row with 27 values | `row 0 must have 28 values, got 27` |
| missing `image` field / `{}` | `missing required field 'image'` |
| strings, booleans, null, flat 784-value list | `'image' must be a 28 x 28 array of numbers (strings, booleans and nulls are not accepted)` |
| NaN or ±Infinity | `'image' contains NaN or infinite values` |
| raw 0–255 pixels, or other out-of-range values | `values must be normalized pixels in [-0.81020, 2.02266] ...` |
| malformed JSON | `request body is not valid JSON` |

- **Documentation.** Swagger UI at `/docs` and the schema at `/openapi.json` both work (tested). They include a complete valid request example and example 200 and 400 responses.
- **Logging.** Every request is logged (Section 8).

## 4. Task 3 — Tests with pytest

There are 87 tests in `tests/`. They use only files inside `lab10/`: no network access and no dataset download.

| File | Tests | What is checked |
|---|---|---|
| `test_preprocessing.py` | 35 | Normalization identical to torchvision's `ToTensor + Normalize` (max diff < 1e-6); correct 28×28 handling; tensor shape `[1,1,28,28]` and dtype float32; rejection of wrong shapes, out-of-range values, NaN/±inf, non-numeric values and wrong containers; deterministic input hash |
| `test_api.py` (TestClient) | 30 | `/health`, valid `/predict` (10 probabilities in [0,1], sum ≈ 1, argmax = predicted class, same output as direct model inference), 13 invalid payloads → 400, NaN/Infinity tokens → 400, malformed JSON → 400, model loaded once, model-loading failure → 503, every request logged, `/docs` and `/openapi.json` |
| `test_model.py` | 8 | Checksum = model card; deployed model reproduces the original model's probabilities on the 1,000 fixture images (identical argmax, max difference < 1e-5); architecture identical to the Lab 7 class; missing, corrupted, wrong-checksum and incompatible artifacts raise `ModelLoadError` |
| `test_regression.py` (`-m regression`) | 3 | Regression test (below) |
| `test_monitoring.py` | 11 | PSI and KS behaviour, no alert on clean data, alert on shifted data, drift check from the request log, retraining policy rules |

### Regression test

The fixture `tests/fixtures/regression_1000.npz` holds a **fixed** set of 1,000 Fashion-MNIST **test** images:
- chosen with `torch.randperm`, seed 42;
- stored as the original uint8 pixels with their true labels and indices;
- all 10 classes present.

Each image goes through the full service path: client-side normalization → `POST /predict` → validation → model → JSON response.

| Item | Value |
|---|---|
| Lab 8 accuracy of the deployed model | 0.906 (`lab08/results/final_comparison.csv`, "Baseline") |
| Required threshold | 0.906 − 0.02 = **0.886** |
| Measured accuracy on the fixed 1,000 images | **0.906** |
| Correct / incorrect | **906 / 94** |
| Result | **PASS** (`results/regression_results.json`) |

The test suite passes: **87 passed** (`results/ci_local/run1_normal.txt`).

## 5. Task 4 — Load test with Locust and comparison with Lab 9

**Procedure** (`scripts/run_load_tests.py`, `loadtest/locustfile.py`):
- **Server:** one uvicorn worker on the same laptop, PyTorch's default of 4 threads per inference call. Each request runs in FastAPI's thread pool.
- **Warm-up:** 50 requests before the first level.
- **Clients:** Locust, headless, with N users, each sending valid prediction requests back-to-back (no think time), so N is the number of concurrent requests.
- **Requests:** real test images, pre-serialized as JSON (16 KB per request).
- **Timing:** all users started within about 1 second, statistics reset after start-up, **60 s** at each level, 10 s pause between levels.
- **Monitoring:** CPU use was sampled every second.

**Results** (raw files: `results/loadtest/locust_u*_stats.csv` and `*_stats_history.csv`; summary: `results/load_test_summary.csv`):

| Users | Requests | Failures | Failure % | p50 | p95 | p99 | Average | Throughput | Server handler p50 (logged) | CPU total (server / Locust, % of one CPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6,075 | 0 | 0% | **8 ms** | **11 ms** | **19 ms** | 8.4 ms | 116.4 req/s | 2.33 ms | 86% (491% / 33%) |
| 10 | 8,673 | 0 | 0% | **57 ms** | **73 ms** | **120 ms** | 59.8 ms | **166.2 req/s** | 18.88 ms | 90% (432% / 54%) |
| 50 | 8,385 | 0 | 0% | **310 ms** | **350 ms** | **420 ms** | 315.6 ms | 157.5 req/s | 22.52 ms | 90% (457% / 56%) |
| 100 | 7,879 | 0 | 0% | **650 ms** | **770 ms** | **830 ms** | 656.8 ms | 150.6 req/s | 22.33 ms | 91% (437% / 55%) |

(Locust records response times in rounded buckets: exact below 100 ms, 10 ms steps up to 1 s.)

![Latency under load](plots/load_test_latency.png)
![Throughput](plots/load_test_throughput.png)

**Interpretation.**
- **Reliability:** there were no failed requests at any level, including 100 concurrent users, and the laptop stayed responsive.
- **Throughput:** it peaks at **10 users (166 req/s)** and then falls slightly (158 and 151 req/s). The CPU is already saturated (about 90% total), so more concurrency only adds waiting.
- **Little's law explains the latency growth:**
  - latency ≈ users ÷ throughput: 10/166 = 60 ms, 50/157.5 = 317 ms and 100/150.6 = 664 ms, close to the measured averages (60, 316 and 657 ms);
  - at 100 users a request spends about 22 ms being processed (server handler p50) and roughly 630 ms **waiting in the queue** for a free CPU.
- **Thread contention:**
  - The model's own computation per request (logged `inference_ms` p50) grows from 1.9 ms at 1 user to 18–22 ms under load. Concurrent requests each run PyTorch with 4 OpenMP threads, so they compete for the same 4 physical cores.
  - Even at 1 user, the server process used about 4.9 logical CPUs, because PyTorch's OpenMP threads spin-wait between calls.
  - Locust itself used about half a CPU, so some CPU time was taken by the load generator running on the same laptop.

### Offline vs online latency (comparison with Lab 9)

Offline stages were measured with the Lab 9 protocol (single image, 4 threads, 10 warm-up + 100 calls), using `scripts/offline_benchmark.py`:

| Measurement | Type | p50 | p95 | p99 |
|---|---|---|---|---|
| Lab 9 Task 2: model forward (offline, effective clock 3.98 GHz) | offline model inference | 1.077 ms | 1.513 ms | 1.623 ms |
| Lab 10: model forward, same protocol, this session | offline model inference | 1.453 ms | 1.989 ms | 2.124 ms |
| Lab 10: validate + tensor + forward + softmax (service compute path) | offline, in-process | 1.916 ms | 2.487 ms | 2.681 ms |
| Lab 10: JSON parsing + Pydantic validation of one 16 KB request | offline, in-process | 0.574 ms | 0.735 ms | 0.959 ms |
| Server handler time logged by the service, 1 user | online, server side | 2.33 ms | 3.69 ms | 8.44 ms |
| Client-observed request, 1 user (Locust) | **online API latency** | **8 ms** | **11 ms** | **19 ms** |

![Latency breakdown](plots/latency_breakdown.png)

**What is being compared.**
- **Offline model inference latency** is the time of one forward pass on a tensor that is already in memory (Lab 9).
- **Online API request latency** is the time from the client sending an HTTP request until it has received and parsed the full response.
- Both are wall-clock milliseconds per single image. The online figure includes everything around the model.

**Clock differences.** Lab 9's value was measured at a known effective clock of about 3.98 GHz. The Lab 10 offline value (1.45 ms) was measured in another session without clock monitoring; Lab 9 showed that this laptop's clock state alone changes latency by up to about 1.5×. Comparisons are therefore made within the Lab 10 session.

**Where the overhead comes from (1 user).** The online p50 of 8 ms is about **5.5× the offline model time** (1.45 ms):
- **Application execution:** the server handler takes 2.33 ms: input validation, tensor conversion, inference and softmax (about 1.9 ms offline), plus hashing and log statistics.
- **JSON serialization and validation:** parsing the 16 KB JSON body and Pydantic's strict type checks add about 0.6 ms before the handler starts. Response serialization is negligible (0.004 ms).
- **HTTP communication and request handling:** the remaining roughly 5 ms is spent outside the handler:
  - opening and handling the HTTP request over loopback;
  - uvicorn reading the body and handing the request to FastAPI's thread pool;
  - Locust's own Python HTTP client sending the request and parsing the response.
- **Scheduling and concurrency:** with more users, waiting for a CPU dominates (Little's law above). The model itself becomes slower because of thread contention.

**Conclusion.** The model is a small part of online latency. A single request costs about 8 ms end-to-end, compared with about 1.1–1.5 ms of model inference. Under concurrency, queueing and CPU contention dominate everything else.

## 6. Task 5 — GitHub Actions CI

### What CI is and what the workflow does

Continuous integration runs the build and the tests automatically on a clean machine whenever code is pushed. An error — a broken endpoint, a preprocessing change, or a model that no longer meets the accuracy threshold — is detected before the code is deployed. Here, CI runs the complete pytest suite, including the 1,000-image regression test.

### Configuration (`lab10/.github/workflows/tests.yml`)

| Item | Configuration |
|---|---|
| Location | `lab10/.github/workflows/tests.yml`. GitHub only executes workflows in `.github/workflows/` at the **repository root**, so an identical copy is placed at `.github/workflows/lab10-tests.yml`; its paths assume the repository root. |
| Triggers | `push` (every push, all branches, no path filter) and `workflow_dispatch` (manual) with the boolean input `simulate_failure`, default `false` |
| Runner and Python | `ubuntu-latest`, `actions/setup-python@v5` with **Python 3.11** and pip caching |
| Dependencies | `pip install -r requirements-ci.txt`: CPU-only `torch==2.3.1+cpu` from the official PyTorch index, numpy 1.26.4, scipy 1.13.1, pandas 2.2.2, PyYAML 6.0.3, fastapi 0.111.0, pydantic 2.13.5, httpx 0.27.0, uvicorn 0.30.1, pytest 8.2.2 (same versions as the local environment; no Locust, MLflow or CodeCarbon) |
| Test command | `python -m pytest -v --junitxml=test-results.xml` in `lab10/`: all preprocessing, API, model, monitoring and regression tests |
| Independence | Everything the tests need is committed in `lab10/`: model artifact 3.9 MB, regression fixture 0.5 MB, drift reference 0.05 MB. No dataset download, no GPU, no absolute paths. |
| Reporting | Job summary table (`scripts/ci_summary.py`) and the JUnit report uploaded as an artifact |
| Failure demonstration | Last step, `if: github.event_name == 'workflow_dispatch' && inputs.simulate_failure`, runs `scripts/ci_failure_demo.py`, which prints a GitHub error annotation explaining the intentional failure and exits with code 1 |

**A storage problem found and fixed.** The root `.gitignore` contains the rule `data/`, which ignores *every* folder named `data`. The regression fixture was originally stored in `lab10/tests/data/`, where Git would have ignored it, and the regression test would have failed on GitHub. I moved it to `lab10/tests/fixtures/` rather than changing the root `.gitignore`.

### Passing and deliberately failing runs

- **Normal run:** every push, or a manual run with `simulate_failure = false`. All tests run, the demonstration step is skipped and the run is **green**.
- **Deliberately failing run:** a manual run with `simulate_failure = true`. All tests run and pass, then the clearly labelled step *"CI failure demonstration (manual runs with simulate_failure = true only)"* fails with the annotation *"Lab 10 CI failure demonstration: INTENTIONAL FAILURE: this step was deliberately triggered for the Lab 10 CI demonstration …"*, and the run is **red**.
  - This failure is expected: it demonstrates that CI reports a failing job.
  - No test is broken, there is no permanently failing test, and a push can never take this path, because the input exists only for manual runs.
  - Returning to normal needs no code change: just start the next run with `simulate_failure = false`.

**Steps on GitHub** (to be done by the student after pushing Lab 10):
1. Open the repository on GitHub.
2. Select **Actions**.
3. Select the workflow **Lab 10 tests**.
4. Select **Run workflow** and choose branch `master`. Leave **simulate_failure** unticked (false).
5. Run it and capture the successful (green) result.
6. Repeat with **simulate_failure** ticked (true).
7. Capture the intentional failure: the red run, with the failed demonstration step and its annotation.
8. Run it again with **simulate_failure** unticked to confirm normal operation.

### Local verification (evidence available before pushing)

`scripts/run_ci_locally.py` parsed the workflow and executed its commands locally. The report is `results/ci_local/ci_verification_report.md`.

**Static checks:**
- the YAML is valid;
- the triggers are `push` and `workflow_dispatch`;
- the input `simulate_failure` is boolean with default false;
- Python is 3.11;
- the failure step comes after the test step.

**The failure-step condition, evaluated for each way the workflow can start:**

| Start | Demonstration failure step runs? |
|---|---|
| push | no |
| manual, `simulate_failure = false` | no |
| manual, `simulate_failure = true` | yes |

**Local runs:**

| Local run | Simulates | Result |
|---|---|---|
| run 1 | push / manual false | success: **87 passed** |
| run 2 | manual, `simulate_failure = true` | tests **87 passed**, then demonstration step exit code 1 → **failure, as designed** |
| run 3 | `pytest -m regression` | success: 3 passed |
| run 4 | a copy of `lab10/` alone (fresh-checkout simulation) | success: 86 passed, 1 skipped (Lab 7 comparison test, which needs the rest of the repository) |

**Status:** the workflow is ready for GitHub execution (root copy in place). **No GitHub Actions run has been executed or observed yet**, because that requires a push. The real passing and failing runs and their screenshots are left to the student.

## 7. Task 6 — Monitoring, drift detection, alerting and retraining policy

### Request logging

Every request to `/predict` is appended to `logs/requests.jsonl` as one JSON object:
- `time` (UTC), `request_id` and HTTP `status`;
- `input_hash`: SHA-256 of the validated float32 image; the raw image is never stored;
- `prediction`, `predicted_label` and `confidence`;
- `latency_ms` (handler) and `inference_ms` (model);
- `input_mean` and `input_std`, needed for drift detection.

Rejected requests are logged too, with their error message. Writes are protected by a lock, so concurrent requests cannot corrupt the file.

### Drift detection (`monitoring/drift.py`)

- **Reference:** the per-image mean and standard deviation (in normalized units) of **5,000 random training images** (seed 42), stored in `monitoring/reference_stats.npz`.
- **Recent data:** the same two statistics for the last 500 successful requests in the request log.
- **Tests, for each statistic:**
  - Kolmogorov-Smirnov two-sample test (`scipy.stats.ks_2samp`): **alert if p < 0.01**;
  - Population Stability Index with 10 reference-quantile bins: **alert if PSI > 0.2**.
- **Output:** each check appends an `OK` or `ALERT` line, with all statistics and reasons, to `logs/alerts.jsonl`.

### Simulated drift (`scripts/simulate_drift.py`)

Five simulated days of 500 requests each went through the real service: **2,500 logged requests**.
- **Days 1–2:** normal test images.
- **Days 3–5:** the same kind of images **40 grey levels brighter** (clipped to 0–255), like a brighter camera or lighting change.

The shifted images are still valid inputs, so the API accepts them; only monitoring can notice the change. The day labels are simulated calendar dates; the log timestamps are real.

| Day | Input shift | KS p (mean) | PSI (mean) | KS p (std) | PSI (std) | Alert log | Accuracy (labels known) |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 0.28 | 0.020 | 0.94 | 0.013 | OK | 92.2% |
| 2 | 0 | 0.72 | 0.014 | 0.20 | 0.020 | OK | 89.0% |
| 3 | +40 | 4.9e-87 | 2.73 | 3.5e-08 | 0.73 | **ALERT** | 87.2% |
| 4 | +40 | 2.3e-85 | 2.39 | 6.5e-08 | 0.71 | **ALERT** | 83.2% |
| 5 | +40 | 4.9e-87 | 2.73 | 3.5e-08 | 0.73 | **ALERT** | 87.2% |

![Drift monitoring](plots/drift_monitoring.png)

`logs/alerts.jsonl` contains exactly `OK, OK, ALERT, ALERT, ALERT`. Each ALERT line states its reasons, for example *"KS p-value 4.92e-87 < 0.01 for input mean"* and *"PSI 2.731 > 0.2 for input mean"*. That file is the drift-alert demonstration in the logs.

The brightness shift also reduced accuracy by 5.0 points (92.2 → 87.2%, same images) and 5.8 points (89.0 → 83.2%), so this drift really matters for the model.

**Sensitivity.** A sweep on the same 500 images showed that a shift of just **5 grey levels** already triggers the KS alert (p = 7e-5), while PSI first exceeds 0.2 at **20 grey levels** (PSI 0.73). The KS test with 500 samples is very sensitive, and PSI is the more tolerant check.

### Retraining trigger policy (`monitoring/retraining_policy.py`)

Retrain the model when **either**:
1. a drift alert is raised on **3 consecutive calendar days**. A day without an alert, or without a check, resets the count. A single alert only notifies the team; it does not retrain, because one day can be noise or a temporary input fault.
2. **or** accuracy on labelled feedback data drops by **more than 5 percentage points** below the reference accuracy of 90.60%, i.e. below 85.60%.

Applied to the simulation:
- With labels available, rule 2 triggered first, on **day 4 (2026-12-04)**: accuracy 83.2% was 7.4 points below the reference.
- With the drift rule alone (no labels, the usual situation in production), retraining triggers on **day 5 (2026-12-05)**, after alerts on days 3, 4 and 5.

Both outcomes are stored in `results/drift_simulation.json` and covered by unit tests: a streak triggers, an interrupted streak does not, a missing day resets the streak, a 5.6-point drop triggers and a 4.6-point drop does not.

### Hidden technical debt

1. **Training–serving skew through duplicated preprocessing.**
   - The normalization constants (0.2860 / 0.3530) and the "client sends normalized values" contract exist in several places: the Lab 7 training scripts, `lab10/configs/config.yaml`, `normalize_pixels` and every client (including the Locust script).
   - If one copy changes, or a client forgets to normalize, the model silently receives the wrong inputs. Raw 0–255 pixels are rejected by the range check, but un-normalized 0–1 pixels fall inside the valid range and **cannot be detected** by validation.
   - The test comparing `normalize_pixels` with torchvision reduces the risk. A cleaner design would accept raw pixels and normalize on the server from one shared preprocessing module.
2. **Copied model artifact and architecture, without a model registry.**
   - The service carries a copy of the checkpoint and of the `OversizedCNN` class. Which version is deployed is recorded only in a hand-maintained model card and config.
   - Retraining would require manually updating the file, the checksum, the card, the regression threshold and the fixture together. That is glue code and configuration debt (Sculley et al.), and it gets harder as models multiply.
   - The checksum check and the architecture-equivalence test catch mismatches, but a model registry with versioned artifacts and automatic regression gating would remove the manual step.

Other, smaller debts:
- Drift monitoring uses only two summary statistics, so changes in shape or content with the same brightness would be missed.
- Retraining needs labels that the system does not yet collect.
- The CI workflow exists twice (lab10 deliverable and root copy) and the two must be kept in sync.
- Serving configuration (threads per request, one worker) has a large effect under load and is not yet tuned or tested.

## 8. Task 7 — Commit, Docker and project milestone

- **Commit:** left to the student by instruction. No Git operations were performed while preparing this lab. The files to commit are all inside `lab10/`; `logs/`, `results/` and `plots/` are the evidence.
- **Docker (optional):** a `Dockerfile` (python:3.11-slim, non-root user, health check) and `.dockerignore` are provided. They have **not been built or tested**, because Docker is not installed on the laptop.
- **Deployed prototype (milestone):** the Fashion-MNIST classifier runs as a working local web service (uvicorn + FastAPI) with an interactive Swagger UI, tests, CI configuration and monitoring. This is the deployed prototype for this lab. The individual project from the Lab 6 proposal (heart-failure prediction) does not yet have a trained model in the repository, so it is not deployed here.

## 9. Limitations

1. **No GitHub Actions run observed yet.** Only local verification exists until Lab 10 and the root workflow file are pushed. The CPU-only PyTorch install on GitHub runners and the cloud runtime have therefore not been observed.
2. **Load generator and server shared one 4-core laptop.** Locust used about half a CPU, and CPU use was already about 86–91% at every level. The absolute results are specific to this machine and to a single uvicorn worker with PyTorch's default threads.
3. **Load-test rerun.** The first load-test run was repeated, because its CPU sampling missed child processes (the venv's `python.exe` is a launcher). The latency and throughput reported here all come from the complete rerun.
4. **Different sessions.** The Lab 9 and Lab 10 offline latencies were measured in different sessions; the CPU clock was not monitored in Lab 10.
5. **Drift detection is limited.** It uses two per-image statistics; the drift was simulated (a brightness shift), and the "days" were simulated.
6. **No labelled feedback.** Labelled data for the accuracy rule is not collected by the service.
7. **Docker untested**, as noted in Section 8.

## 10. Conclusion

- **Task 1:** the Lab 8 Baseline FP32 CNN (90.60%) was selected after measuring all candidates. It is deployed as a checksum-verified copy with a model card and a strict input contract: 28×28, float32, normalized, finite, in range. The output is 10 class probabilities.
- **Task 2:** the FastAPI service loads the model once at start-up, serves `GET /health` and `POST /predict`, rejects every invalid input with a clear HTTP 400, refuses to serve a missing model (503), and documents itself at `/docs`.
- **Task 3:** 87 pytest tests cover preprocessing, the API, the model and monitoring. The regression test scores **906/1,000 = 90.6%**, above the required **88.6%**.
- **Task 4:** under load with no failures, p50/p95/p99 rose from 8/11/19 ms (1 user) to 650/770/830 ms (100 users), with peak throughput of 166 req/s at 10 users. Online latency at 1 user is about 5.5× the offline model time, and under concurrency queueing dominates.
- **Task 5:** the GitHub Actions workflow runs the full suite with Python 3.11 on every push, and has a manual, clearly labelled failing demonstration path. It is verified locally and ready for GitHub (root copy in place).
- **Task 6:** every request is logged. KS and PSI drift detection raised ALERTs exactly on the three shifted days, and the retraining policy triggered on the accuracy rule (day 4) and on the drift rule alone (day 5). Two main sources of hidden technical debt were identified: duplicated preprocessing, and copied artifacts without a registry.
