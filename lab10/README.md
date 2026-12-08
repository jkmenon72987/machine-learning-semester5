# Lab 10 — Deployment and MLOps

**Student:** Jishnu Krishna Menon (72987) · Vistula University · B.Eng. Artificial Intelligence · Machine Learning

A FastAPI inference service for the Fashion-MNIST CNN from Labs 7–9, with pytest tests, a Locust load test, a GitHub Actions workflow, request logging, drift detection and a retraining policy. The full write-up is in [report.md](report.md).

## Tasks (from the lab manual)

| # | Task | Where |
|---|---|---|
| 1 | Final model artifact, input/output schema | `model/`, `scripts/select_model.py`, `scripts/build_artifacts.py` |
| 2 | FastAPI service: model loaded once, `POST /predict`, `GET /health`, HTTP 400 on invalid input | `app/` |
| 3 | pytest: preprocessing, API (TestClient), regression on fixed 1,000 images (threshold 0.886) | `tests/` |
| 4 | Locust load test at 1/10/50/100 users, p50/p95/p99, comparison with Lab 9 | `loadtest/`, `scripts/run_load_tests.py`, `scripts/offline_benchmark.py` |
| 5 | GitHub Actions: install dependencies and run tests on every push; passing and deliberately failing run | `.github/workflows/tests.yml` |
| 6 | Request log, KS/PSI drift detection, simulated drift with alerts, retraining policy, technical debt | `app/request_logger.py`, `monitoring/`, `scripts/simulate_drift.py`, `logs/` |
| 7 | Commit (done by the student), optional Docker, deployed prototype | `Dockerfile` |

## Folder structure

```
lab10/
├── .github/workflows/tests.yml   CI workflow (copy to the repository root to activate, see below)
├── app/                          FastAPI service
│   ├── main.py                   app factory, lifespan model loading, /health, /predict, 400 handling
│   ├── preprocessing.py          input contract: validation, normalization, tensor conversion
│   ├── model.py                  OversizedCNN definition, checksum-verified loading, inference
│   ├── schemas.py                Pydantic request/response models (Swagger examples)
│   ├── request_logger.py         logs/requests.jsonl writer
│   └── settings.py               configuration and paths
├── configs/config.yaml           all settings (normalization, thresholds, load-test plan)
├── model/                        deployed artifact (fashion_mnist_cnn_fp32.pth) + model_card.json
├── monitoring/                   drift.py (KS + PSI), retraining_policy.py, reference_stats.npz
├── tests/                        pytest suite + fixtures/regression_1000.npz
├── loadtest/locustfile.py        Locust user (valid prediction requests)
├── scripts/                      selection, artifact build, load test, offline benchmark,
│                                 drift simulation, local CI verification, plots, verification
├── logs/                         requests.jsonl, alerts.jsonl (drift demonstration)
├── results/                      JSON/CSV evidence (see table below)
├── plots/                        PNG figures
├── Dockerfile, requirements-ci.txt, pytest.ini
├── report.md
└── README.md
```

## Environment and installation

Developed on Windows 11, Python 3.11.8, CPU only, using the project's `.venv`. All packages were already installed: torch 2.3.1+cpu, fastapi 0.111.0, pydantic 2.13.5, uvicorn 0.30.1, pytest 8.2.2, httpx 0.27.0, locust 2.28.0, scipy 1.13.1, numpy 1.26.4.

To install only what the service and its tests need (as CI does):

```powershell
pip install -r lab10\requirements-ci.txt
```

## Run the service (from `lab10/`)

```powershell
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010
```

- Swagger UI: http://127.0.0.1:8010/docs
- OpenAPI schema: http://127.0.0.1:8010/openapi.json
- Health check: `GET /health`

**Request** (`POST /predict`, `Content-Type: application/json`): one image as 28 rows of 28 numbers, normalized exactly like training:

```
normalized = (pixel / 255 - 0.2860) / 0.3530      valid range [-0.81020, 2.02266]
{"image": [[-0.8102, -0.8102, ...28 values], ...28 rows]}
```

`app.preprocessing.normalize_pixels(pixels)` is the reference implementation for clients.

**Response:** `request_id`, `predicted_class` (0–9), `predicted_label`, `confidence`, `probabilities` (10 values summing to 1) and `model_version`. Invalid input returns **HTTP 400** with a message explaining the problem.

## Tests (from `lab10/`)

```powershell
..\.venv\Scripts\python.exe -m pytest -v
```

```powershell
..\.venv\Scripts\python.exe -m pytest -m regression
```

The first command runs all 87 tests. The second runs only the 1,000-image regression test, which writes `results/regression_results.json`.

## Experiments (from the project root)

```powershell
.\.venv\Scripts\python.exe lab10\scripts\run_load_tests.py
```

```powershell
.\.venv\Scripts\python.exe lab10\scripts\offline_benchmark.py
```

```powershell
.\.venv\Scripts\python.exe lab10\scripts\simulate_drift.py
```

```powershell
.\.venv\Scripts\python.exe lab10\scripts\run_ci_locally.py
```

```powershell
.\.venv\Scripts\python.exe lab10\scripts\generate_plots.py
```

```powershell
.\.venv\Scripts\python.exe lab10\scripts\verify_lab10.py
```

`run_load_tests.py` takes about 5 minutes. It starts the server itself on port 8010, so close other programs and leave the laptop alone while it runs. `select_model.py` and `build_artifacts.py` read the Lab 7/8 checkpoints and the local `data/` folder; they only need to be re-run to rebuild the artifacts that are already in `lab10/`.

## GitHub Actions (Task 5)

**What CI is.** Continuous integration automatically builds and tests the code on a clean machine every time it changes. A change that breaks the service or lowers the model's accuracy is therefore noticed immediately, not after deployment.

**Activating the workflow.** GitHub only runs workflow files stored in `.github/workflows/` at the **root** of the repository. The deliverable is `lab10/.github/workflows/tests.yml`. An identical copy is at `.github/workflows/lab10-tests.yml` in the repository root, which is the file GitHub runs; keep the two in sync. Its paths assume the repository root.

**Triggers.**
- `push`: every push to any branch, with no path filter.
- `workflow_dispatch`: a manual run from the Actions tab, with one boolean input, `simulate_failure` (default `false`).

**Steps.**
1. Check out the repository.
2. Set up **Python 3.11** on `ubuntu-latest`.
3. Install dependencies: `pip install -r requirements-ci.txt`. This is the CPU-only PyTorch wheel from the official PyTorch index plus numpy, scipy, pandas, PyYAML, fastapi, pydantic, httpx, uvicorn and pytest, with versions pinned to the project environment.
4. Run `python -m pytest -v --junitxml=test-results.xml` in `lab10/`. This covers the preprocessing, API, model, monitoring and 1,000-image regression tests. Everything they need (model artifact, regression fixture, drift reference) is committed inside `lab10/`, so no dataset download or local path is needed.
5. Write a summary table to the run page and upload the JUnit report as an artifact.
6. Run the *CI failure demonstration* step, **only** for a manual run with `simulate_failure = true`.

**Identifying a successful run.** In the Actions tab the run has a green check mark. The job `pytest (Python 3.11, CPU)` shows every step green, the step "CI failure demonstration" is shown as *skipped*, and the run summary shows the test table with 0 failed tests.

**Demonstration on GitHub** (after the student has pushed Lab 10 and `.github/workflows/lab10-tests.yml`):

1. Open the repository on GitHub.
2. Select the **Actions** tab.
3. Select the workflow **Lab 10 tests** in the left-hand list.
4. Click **Run workflow**, choose the branch (`master`), and leave **simulate_failure** unticked (false).
5. Click the green **Run workflow** button. Wait for the run to finish and capture the successful (green) result.
6. Click **Run workflow** again, this time ticking **simulate_failure** (true), and run it.
7. Capture the intentional failure. The tests pass; then the step *"CI failure demonstration (manual runs with simulate_failure = true only)"* fails with the annotation *"Lab 10 CI failure demonstration: INTENTIONAL FAILURE: this step was deliberately triggered …"*. The run is marked red.
8. Run the workflow once more with **simulate_failure** unticked to confirm that normal operation is green again.

**Why the failing run is expected.** It is a controlled demonstration: the run fails on purpose to show that CI really reports a failing job. No test was broken, so a push can never fail this way. **Returning to normal** only requires starting the next run with `simulate_failure = false`; nothing needs to be changed or reverted. Any push also runs the normal path.

**Local verification.** `scripts/run_ci_locally.py` checks the YAML statically (triggers, input, step order, failure-step condition) and runs the workflow's commands locally:

| Run | Result |
|---|---|
| Normal path | 87 passed |
| `simulate_failure = true` path | tests pass, then the demo step exits with code 1 |
| `pytest -m regression` | 3 passed |
| Clean copy of `lab10/` alone | 86 passed, 1 skipped (the Lab 7 comparison test, which needs the rest of the repository) |

The results are in `results/ci_local/ci_verification_report.md`. **No GitHub Actions run has been executed yet**; that requires the push above.

## Where results are saved

| Task | Evidence |
|---|---|
| 1 | `results/model_selection.json`, `model/model_card.json` |
| 3 | `results/regression_results.json`, `results/ci_local/run1_normal.txt` / `.xml` |
| 4 | `results/load_test_summary.json` / `.csv`, raw Locust CSVs and logs in `results/loadtest/`, `results/offline_benchmark.json`, `plots/load_test_latency.png`, `plots/load_test_throughput.png`, `plots/latency_breakdown.png` |
| 5 | `results/ci_local/` (summary, verification report, pytest output of every run) |
| 6 | `logs/requests.jsonl`, `logs/alerts.jsonl`, `results/drift_simulation.json`, `plots/drift_monitoring.png` |
| all | `results/verification_report.json` |

## Docker (optional)

```powershell
docker build -t fashion-mnist-api lab10
```

```powershell
docker run -p 8010:8010 fashion-mnist-api
```

The Dockerfile has not been built or tested, because Docker is not installed on the development laptop.
