"""
Lab 10 - Task 6: input drift detection.

Reference distribution: per-image mean and standard deviation (normalized
units) of 5,000 random Fashion-MNIST TRAINING images (monitoring/reference_stats.npz).
Recent distribution: the same two statistics of the most recent successful
requests, read from logs/requests.jsonl (the service logs them per request).

Two tests per feature:
  * Kolmogorov-Smirnov two-sample test (scipy.stats.ks_2samp)  -> alert if p < 0.01
  * Population Stability Index with 10 reference-quantile bins -> alert if PSI > 0.2
An alert is raised if any test on any feature crosses its threshold.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

from app.request_logger import read_log
from app.settings import CONFIG, lab_path

MON = CONFIG["monitoring"]
FEATURES = ("mean", "std")


def load_reference(path=None):
    data = np.load(path or lab_path(MON["reference_file"]))
    return {feature: data[feature].astype(np.float64) for feature in FEATURES}


def psi(reference, current, bins=MON["psi_bins"], eps=1e-4):
    """Population Stability Index: sum((cur% - ref%) * ln(cur% / ref%)) over reference-quantile bins."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_share = np.histogram(reference, edges)[0] / len(reference)
    cur_share = np.histogram(current, edges)[0] / len(current)
    ref_share, cur_share = np.clip(ref_share, eps, None), np.clip(cur_share, eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def check_drift(reference, current):
    """Compare current feature samples with the reference. `current` = {"mean": [...], "std": [...]}."""
    results, reasons = {}, []
    for feature in FEATURES:
        ks = stats.ks_2samp(reference[feature], current[feature])
        value = psi(reference[feature], current[feature])
        results[feature] = {"ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue), "psi": value,
                            "reference_median": float(np.median(reference[feature])),
                            "current_median": float(np.median(current[feature]))}
        if ks.pvalue < MON["ks_p_threshold"]:
            reasons.append(f"KS p-value {ks.pvalue:.2e} < {MON['ks_p_threshold']} for input {feature}")
        if value > MON["psi_threshold"]:
            reasons.append(f"PSI {value:.3f} > {MON['psi_threshold']} for input {feature}")
    return {"alert": bool(reasons), "reasons": reasons, "features": results,
            "thresholds": {"ks_p": MON["ks_p_threshold"], "psi": MON["psi_threshold"]}}


def recent_window(log_path, window=MON["window_size"]):
    """Feature samples of the last `window` successful predictions in the request log."""
    records = [r for r in read_log(log_path) if r.get("status") == 200 and r.get("input_mean") is not None]
    records = records[-window:]
    return {"mean": [r["input_mean"] for r in records], "std": [r["input_std"] for r in records]}, records


def run_check(log_path, alerts_path=None, reference=None, window=MON["window_size"], label=None):
    """Drift check on the recent request window; appends an ALERT/OK line to the alerts log."""
    reference = reference or load_reference()
    current, records = recent_window(log_path, window)
    if len(records) < 30:
        return {"alert": False, "reasons": ["not enough requests for a drift check"], "window": len(records)}
    result = check_drift(reference, current)
    result.update({
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label": label, "window": len(records),
        "window_first_request": records[0]["time"], "window_last_request": records[-1]["time"],
        "level": "ALERT" if result["alert"] else "OK",
    })
    if alerts_path:
        path = Path(alerts_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as file:
            file.write(json.dumps(result, separators=(",", ":")) + "\n")
    return result
