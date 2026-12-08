"""Append-only JSON Lines request log (logs/requests.jsonl), safe for concurrent requests."""

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


class RequestLogger:
    """One JSON object per line: time, input hash, prediction, confidence, latency, status.

    The raw image is never stored - only its SHA-256 hash and two summary
    statistics (mean, std) that the drift monitor needs.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, **fields):
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "unix_time": round(time.time(), 3), **fields}
        line = json.dumps(record, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as file:
            file.write(line + "\n")
        return record


def read_log(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
