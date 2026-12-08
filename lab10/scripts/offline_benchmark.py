"""
Lab 10 - Task 4: offline latency of the deployed model and of each request stage,
measured with the Lab 9 protocol (10 warm-up + 100 timed calls, perf_counter_ns,
4 PyTorch threads, single image), and the Lab 9 offline results for comparison.

Stages measured in-process (no HTTP):
  A. model forward only (deployed artifact)            - same quantity as Lab 9 Task 2
  B. validate_image + to_tensor + forward + softmax     - the service's compute path
  C. JSON parse (json.loads) + Pydantic validation of a 28x28 request body
  D. JSON serialization of the response
These separate model time from request-handling overhead.

Output: results/offline_benchmark.json
"""

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))

from app.model import load_model, load_model_card, predict_proba  # noqa: E402
from app.preprocessing import normalize_pixels, to_tensor, validate_image  # noqa: E402
from app.schemas import PredictRequest, PredictResponse  # noqa: E402
from app.settings import CONFIG, MODEL_CARD_PATH, MODEL_PATH  # noqa: E402


def measure(function, inputs, warmup=10, repetitions=100):
    for i in range(warmup):
        function(inputs[i % len(inputs)])
    times = []
    for i in range(repetitions):
        start = time.perf_counter_ns()
        function(inputs[(warmup + i) % len(inputs)])
        times.append((time.perf_counter_ns() - start) / 1e6)
    array = np.asarray(times)
    return {"p50_ms": float(np.percentile(array, 50)), "p95_ms": float(np.percentile(array, 95)),
            "p99_ms": float(np.percentile(array, 99)), "mean_ms": float(array.mean()),
            "warmup": warmup, "repetitions": repetitions}


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    model = load_model(MODEL_PATH, expected_sha256=load_model_card(MODEL_CARD_PATH)["artifact_sha256"])
    data = np.load(LAB_DIR / CONFIG["regression"]["fixture"])
    arrays = [normalize_pixels(p) for p in data["images_uint8"][:110]]
    tensors = [to_tensor(a) for a in arrays]
    lists = [a.tolist() for a in arrays]
    bodies = [json.dumps({"image": l}) for l in lists]
    probabilities = predict_proba(model, tensors[0])[0].numpy().astype(np.float64)
    response = PredictResponse(request_id="0" * 32, predicted_class=int(probabilities.argmax()),
                               predicted_label="x", confidence=float(probabilities.max()),
                               probabilities=probabilities.tolist(), model_version="1.0.0")

    with torch.inference_mode():
        stages = {
            "A_model_forward": measure(lambda t: model(t), tensors),
            "B_validate_tensor_forward_softmax": measure(lambda l: predict_proba(model, to_tensor(validate_image(l))), lists),
            "C_json_parse_and_pydantic_validation": measure(lambda b: PredictRequest.model_validate(json.loads(b)), bodies),
            "D_response_serialization": measure(lambda _: response.model_dump_json(), [None]),
        }

    lab9 = {}
    lab9_path = ROOT / "lab09" / "results" / "latency_summary.json"
    if lab9_path.exists():   # read-only
        summary = json.loads(lab9_path.read_text(encoding="utf-8"))
        lab9 = {"source": "lab09/results/latency_summary.json (Task 2, controlled repeat)",
                **{k: summary["measured"][k] for k in ("p50_ms", "p95_ms", "p99_ms", "mean_ms")},
                "throughput_images_per_s": summary["throughput_images_per_s"],
                "effective_clock_mhz_during_measurement": summary.get("monitor", {}).get("segment_mean_clock_mhz", {}).get("protocol_run")}
    output = {
        "task": "Task 4 - offline latency (same protocol as Lab 9)",
        "protocol": "single image, 4 PyTorch threads, 10 warm-up + 100 timed calls, perf_counter_ns",
        "request_body_bytes": len(bodies[0].encode("utf-8")),
        "stages": stages,
        "lab9_offline_model_latency": lab9,
    }
    (LAB_DIR / "results").mkdir(exist_ok=True)
    (LAB_DIR / "results" / "offline_benchmark.json").write_text(json.dumps(output, indent=4), encoding="utf-8")
    for name, s in stages.items():
        print(f"{name:40s} p50 {s['p50_ms']:.3f} ms  p95 {s['p95_ms']:.3f}  p99 {s['p99_ms']:.3f}")
    if lab9:
        print(f"Lab 9 offline model latency p50 {lab9['p50_ms']:.3f} ms")


if __name__ == "__main__":
    main()
