"""
Lab 10 - Task 4: run the Locust load test at 1, 10, 50 and 100 concurrent users.

Procedure (identical for every level):
  * one uvicorn server (1 worker, default 4 PyTorch threads) is started once
    and warmed up with 50 requests;
  * Locust runs headless for 60 s with N users, no think time, all users
    spawned within ~1 s, statistics reset after spawning (steady state only);
  * 10 s pause between levels;
  * during each level, total CPU utilisation and the server's and Locust's own
    CPU use are sampled every second (psutil) to detect overload.

Raw outputs:
  results/loadtest/locust_u{N}_stats.csv, _stats_history.csv, _failures.csv, locust_u{N}.log
  server-side per-request timings come from the service's request log
  (logs/loadtest_requests.jsonl, summarised then deleted because of its size).
Summary: results/load_test_summary.json and results/load_test_summary.csv
"""

import contextlib
import csv
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import requests

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from app.request_logger import read_log  # noqa: E402
from app.preprocessing import normalize_pixels  # noqa: E402
from app.settings import CONFIG  # noqa: E402

LT = CONFIG["load_test"]
SERVER_LOG = LAB_DIR / "logs" / "loadtest_requests.jsonl"
BASE_URL = f"http://{LT['host']}:{LT['port']}"


class ProcessTree:
    """CPU % of a process AND its children. On Windows the venv python.exe is a launcher
    that starts the real interpreter as a child process, so the parent alone shows ~0 %."""

    def __init__(self, pid):
        self.root = psutil.Process(pid)
        self.known = {}

    def cpu_percent(self):
        try:
            processes = [self.root] + self.root.children(recursive=True)
        except psutil.Error:
            return None
        total = 0.0
        for process in processes:
            if process.pid not in self.known:          # first call only primes the counter
                self.known[process.pid] = process
                with contextlib.suppress(psutil.Error):
                    process.cpu_percent(None)
                continue
            with contextlib.suppress(psutil.Error):
                total += self.known[process.pid].cpu_percent(None)
        return total   # % of ONE logical CPU (can exceed 100)


class CpuSampler(threading.Thread):
    """Samples total CPU %, server-tree CPU % and Locust-tree CPU % every second."""

    def __init__(self, server_pid):
        super().__init__(daemon=True)
        self.server = ProcessTree(server_pid)
        self.locust = None
        self.samples = []
        self.stop_event = threading.Event()

    def run(self):
        psutil.cpu_percent(None)
        self.server.cpu_percent()
        while not self.stop_event.wait(1.0):
            locust_cpu = self.locust.cpu_percent() if self.locust is not None else None
            self.samples.append({"total": psutil.cpu_percent(None), "server": self.server.cpu_percent(),
                                 "locust": locust_cpu})


def wait_for_server(timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{BASE_URL}/health", timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become healthy")


def locust_row(stats_csv):
    with open(stats_csv, newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["Name"] == "POST /predict":
                return row
    raise RuntimeError(f"no POST /predict row in {stats_csv}")


def percentiles(values):
    if not values:
        return {"count": 0}
    array = np.asarray(values, dtype=float)
    return {"count": int(array.size), "p50_ms": float(np.percentile(array, 50)),
            "p95_ms": float(np.percentile(array, 95)), "p99_ms": float(np.percentile(array, 99)),
            "mean_ms": float(array.mean())}


def main():
    OUT = LAB_DIR / "results" / "loadtest"
    OUT.mkdir(parents=True, exist_ok=True)
    if SERVER_LOG.exists():
        SERVER_LOG.unlink()
    env = {**os.environ, "LAB10_REQUEST_LOG": str(SERVER_LOG), "PYTHONDONTWRITEBYTECODE": "1"}
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", LT["host"],
                               "--port", str(LT["port"]), "--workers", "1", "--log-level", "warning"],
                              cwd=LAB_DIR, env=env)
    rows = []
    try:
        wait_for_server()
        fixture = np.load(LAB_DIR / CONFIG["regression"]["fixture"])
        payload = {"image": normalize_pixels(fixture["images_uint8"][0]).tolist()}
        for _ in range(LT["warmup_requests"]):
            requests.post(f"{BASE_URL}/predict", json=payload, timeout=10).raise_for_status()

        for users in LT["users"]:
            prefix = OUT / f"locust_u{users}"
            sampler = CpuSampler(server.pid)
            sampler.start()
            start = time.time()
            with open(f"{prefix}.log", "w", encoding="utf-8") as log:
                locust = subprocess.Popen(
                    [sys.executable, "-m", "locust", "-f", str(LAB_DIR / "loadtest" / "locustfile.py"),
                     "--headless", "-u", str(users), "-r", str(users), "--run-time", f"{LT['run_time_s']}s",
                     "--reset-stats", "--host", BASE_URL, "--csv", str(prefix), "--csv-full-history",
                     "--only-summary", "--stop-timeout", "10", "--loglevel", "WARNING"],
                    cwd=LAB_DIR, env=env, stdout=log, stderr=subprocess.STDOUT)
                sampler.locust = ProcessTree(locust.pid)
                locust.wait()
            end = time.time()
            sampler.stop_event.set()
            sampler.join()

            row = locust_row(f"{prefix}_stats.csv")
            count, failures = int(row["Request Count"]), int(row["Failure Count"])
            # server-side timings of the requests handled during this level (spawn ramp excluded)
            server_records = [r for r in read_log(SERVER_LOG)
                              if start + 2 <= r["unix_time"] <= end and r.get("status") == 200]
            log_text = Path(f"{prefix}.log").read_text(encoding="utf-8", errors="ignore")
            cpu = sampler.samples[1:-1] or sampler.samples
            result = {
                "users": users,
                "duration_s": LT["run_time_s"],
                "requests": count,
                "failures": failures,
                "failure_percent": 100 * failures / count if count else None,
                "p50_ms": float(row["50%"]), "p95_ms": float(row["95%"]), "p99_ms": float(row["99%"]),
                "avg_ms": float(row["Average Response Time"]), "max_ms": float(row["Max Response Time"]),
                "throughput_rps": float(row["Requests/s"]),
                "server_handler_ms": percentiles([r["latency_ms"] for r in server_records]),
                "server_inference_ms": percentiles([r["inference_ms"] for r in server_records]),
                "cpu_total_percent_mean": float(np.mean([s["total"] for s in cpu])),
                "cpu_total_percent_max": float(np.max([s["total"] for s in cpu])),
                # process figures are % of ONE logical CPU (8 logical CPUs = 800 %)
                "server_cpu_percent_of_one_cpu_mean": float(np.mean([s["server"] for s in cpu if s["server"] is not None])),
                "locust_cpu_percent_of_one_cpu_mean": float(np.mean([s["locust"] for s in cpu if s["locust"] is not None]))
                if any(s["locust"] is not None for s in cpu) else None,
                "locust_cpu_warning": "CPU usage above" in log_text,
            }
            rows.append(result)
            print(f"{users:3d} users: {count:6d} req, {failures} failures, p50 {result['p50_ms']:.0f} ms, "
                  f"p95 {result['p95_ms']:.0f} ms, p99 {result['p99_ms']:.0f} ms, {result['throughput_rps']:.1f} req/s, "
                  f"server handler p50 {result['server_handler_ms'].get('p50_ms', float('nan')):.2f} ms, "
                  f"CPU {result['cpu_total_percent_mean']:.0f}% (server {result['server_cpu_percent_of_one_cpu_mean']:.0f}%, "
                  f"locust {result['locust_cpu_percent_of_one_cpu_mean'] or 0:.0f}% of one CPU)")
            time.sleep(LT["pause_between_levels_s"])
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()

    total_logged = len(read_log(SERVER_LOG))
    summary = {
        "task": "Task 4 - Locust load test of POST /predict",
        "procedure": {
            "server": "uvicorn, 1 worker, sync FastAPI endpoint (thread pool)",
            "server_torch_threads": "PyTorch default (4)",
            "client": "Locust (headless, same laptop), users = concurrent requests, no think time",
            "duration_per_level_s": LT["run_time_s"], "spawn": "all users within ~1 s, stats reset after spawn",
            "payloads": "200 real test images, normalized, pre-serialized JSON (~15 KB each)",
            "warmup_requests": LT["warmup_requests"], "pause_between_levels_s": LT["pause_between_levels_s"],
            "latency_definition": "client-observed time from sending the request to receiving the full response",
            "locust_rounding": "Locust stores response times in rounded buckets (exact < 100 ms, 10 ms steps up to 1 s, 100 ms steps above)",
        },
        "levels": rows,
        "server_log_records_summarised": total_logged,
    }
    (LAB_DIR / "results" / "load_test_summary.json").write_text(json.dumps(summary, indent=4), encoding="utf-8")
    with open(LAB_DIR / "results" / "load_test_summary.csv", "w", newline="", encoding="utf-8") as file:
        keys = ["users", "requests", "failures", "failure_percent", "p50_ms", "p95_ms", "p99_ms", "avg_ms",
                "max_ms", "throughput_rps", "cpu_total_percent_mean", "cpu_total_percent_max"]
        writer = csv.DictWriter(file, fieldnames=keys + ["server_handler_p50_ms", "server_inference_p50_ms"])
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r[k] for k in keys},
                             "server_handler_p50_ms": r["server_handler_ms"].get("p50_ms"),
                             "server_inference_p50_ms": r["server_inference_ms"].get("p50_ms")})
    SERVER_LOG.unlink(missing_ok=True)   # tens of MB; its per-level summary is kept above
    print("Saved: lab10/results/load_test_summary.json and .csv")


if __name__ == "__main__":
    main()
