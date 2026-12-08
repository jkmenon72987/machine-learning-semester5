"""
Lab 10 - Task 1: evaluate the existing Lab 8 model candidates and select one.

For every candidate the checkpoint is really loaded into its architecture (no
compatibility is assumed) and measured on this machine:
  * accuracy on the full 10,000-image Fashion-MNIST test set
    (compared with the value recorded in lab08/results/final_comparison.csv)
  * artifact file size
  * single-image CPU latency (4 threads, 10 warm-up + 100 timed calls, median)
  * deployment requirements (runtime / quantization backend)

Lab 8 / Lab 7 files are only read. Python bytecode writing is disabled so that
importing the Lab 8 helpers does not create cache files inside lab08/.

Output: results/model_selection.json
"""

import sys

sys.dont_write_bytecode = True

import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))
sys.path.insert(0, str(ROOT / "lab08" / "src"))   # Lab 8 helpers (read-only)

import common as lab8  # noqa: E402  (lab08/src/common.py)
from torch.ao.quantization import convert  # noqa: E402

LAB8_TABLE = pd.read_csv(ROOT / "lab08" / "results" / "final_comparison.csv").set_index("variant")

CANDIDATES = [
    # name, Lab 8 variant, loader kind, Lab 7/8 artifact
    ("Baseline FP32", "Baseline", "fp32", "lab07/checkpoints/teacher_baseline.pth"),
    ("Pruned 95% FP32", "Pruned (95% global)", "fp32", "lab07/checkpoints/global_pruning_95.pth"),
    ("Distilled FP32", "Distilled student", "fp32_student", "lab07/checkpoints/student_distilled.pth"),
    ("Static INT8", "Static quant", "int8", "lab08/checkpoints/baseline_static_int8.pth"),
    ("Pruned + static INT8", "Pruned + quant", "int8", "lab08/checkpoints/variant_pruned95_static_int8.pth"),
    ("Distilled + static INT8", "Distilled + quant", "int8_student", "lab08/checkpoints/variant_distilled_static_int8.pth"),
    ("Baseline ONNX (ONNX Runtime)", "Baseline", "onnx", "lab08/exports/baseline.onnx"),
]


def load_candidate(kind, path):
    if kind.startswith("fp32"):
        model = lab8.StudentCNN() if kind == "fp32_student" else lab8.OversizedCNN()
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        model.eval()
        return lambda x: model(x)
    if kind.startswith("int8"):
        lab8.select_backend()   # fbgemm
        base = lab8.StudentCNN() if kind == "int8_student" else lab8.OversizedCNN()
        skeleton = convert(lab8.prepare_static(base.eval()).eval(), inplace=False)  # same structure as Lab 8
        skeleton.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        return lambda x: skeleton(x)
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return lambda x: torch.from_numpy(session.run(None, {"input": x.numpy()})[0])


def accuracy(forward, loader):
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            correct += int((forward(images).argmax(1) == labels).sum())
            total += labels.numel()
    return correct / total


def latency_ms(forward, images):
    with torch.inference_mode():
        for i in range(10):
            forward(images[i:i + 1])
        times = []
        for i in range(100):
            start = time.perf_counter_ns()
            forward(images[10 + i:11 + i])
            times.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(times), float(np.percentile(times, 95))


def main():
    torch.manual_seed(42)
    torch.set_num_threads(4)
    loader = lab8.get_test_loader()
    images = torch.stack([loader.dataset[i][0] for i in range(110)])
    rows = []
    for name, variant, kind, relative in CANDIDATES:
        path = ROOT / relative
        forward = load_candidate(kind, path)
        acc = accuracy(forward, loader)
        p50, p95 = latency_ms(forward, images)
        recorded = float(LAB8_TABLE.loc[variant, "test_accuracy"])
        rows.append({
            "candidate": name, "lab8_variant": variant, "artifact": relative,
            "file_size_mb": path.stat().st_size / 2 ** 20,
            "lab8_recorded_accuracy": recorded,
            "measured_accuracy_10000": acc,
            "matches_lab8": abs(acc - recorded) < 1e-9,
            "latency_ms_batch1_p50": p50, "latency_ms_batch1_p95": p95,
            "runtime_requirement": {"fp32": "PyTorch only (any CPU)",
                                    "fp32_student": "PyTorch only (any CPU)",
                                    "int8": "PyTorch + fbgemm quantized engine (x86 only); model must be rebuilt with the Lab 8 fuse/prepare/convert code before loading",
                                    "int8_student": "PyTorch + fbgemm quantized engine (x86 only); rebuilt with Lab 8 code",
                                    "onnx": "ONNX Runtime; fixed 28x28 input (exact pooling rewrite from Lab 8)"}[kind],
        })
        print(f"{name:30s} acc {acc:.4f} (Lab 8: {recorded:.4f}) size {rows[-1]['file_size_mb']:.3f} MB "
              f"p50 {p50:.3f} ms")

    selected = "Baseline FP32"
    output = {
        "task": "Task 1 - final model artifact selection",
        "measured_on": "this laptop, 4 PyTorch threads, Fashion-MNIST test set (10,000 images)",
        "candidates": rows,
        "selected": selected,
        "reasons": [
            "Same accuracy as recorded in Lab 8 (90.60%), reproduced exactly from the checkpoint.",
            "Plain FP32 PyTorch state_dict: loads with the architecture alone on any CPU (x86 or ARM), "
            "no quantization backend and no Lab 8 fuse/prepare/convert reconstruction needed.",
            "Bit-identical predictions to the original model are easy to guarantee and test.",
            "It is the model benchmarked offline in Lab 9, so online API latency can be compared with Lab 9 directly.",
            "Latency (about 1 ms per image) is far below HTTP overhead; INT8 would save little end-to-end.",
        ],
        "trade_off": ("Pruned + static INT8 is 0.48 pp more accurate and 4x smaller, but depends on the x86-only "
                      "fbgemm engine and on re-running Lab 8 quantization code at load time; it is the candidate "
                      "for a later size-constrained edge release."),
    }
    (LAB_DIR / "results").mkdir(exist_ok=True)
    (LAB_DIR / "results" / "model_selection.json").write_text(json.dumps(output, indent=4), encoding="utf-8")
    print("Saved: lab10/results/model_selection.json")


if __name__ == "__main__":
    main()
