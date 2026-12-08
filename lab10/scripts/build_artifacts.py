"""
Lab 10 - Task 1: build the deployment artifacts from existing work (no training).

1. model/fashion_mnist_cnn_fp32.pth  - byte-identical copy of the selected
   checkpoint (lab07/checkpoints/teacher_baseline.pth = Lab 8 "Baseline")
2. model/model_card.json             - provenance, checksums, schemas, metrics
3. tests/fixtures/regression_1000.npz    - fixed 1,000 Fashion-MNIST TEST images
   (seed 42), raw uint8 pixels + labels + indices, and the probabilities of
   the ORIGINAL Lab 7 model computed with the ORIGINAL torchvision transform.
   CI runs the regression test from this file - no dataset download needed.
4. monitoring/reference_stats.npz    - per-image mean/std of 5,000 random
   TRAINING images (seed 42), the reference distribution for drift detection.

Lab 7/8 files and the local data/ folder are only read.
"""

import sys

sys.dont_write_bytecode = True

import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torchvision import datasets, transforms  # noqa: E402

LAB_DIR = Path(__file__).resolve().parents[1]
ROOT = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))
sys.path.insert(0, str(ROOT / "lab07" / "src"))

from models import OversizedCNN as Lab7OversizedCNN  # noqa: E402  (original class, read-only)

from app.model import CLASS_NAMES  # noqa: E402
from app.preprocessing import MEAN, STD  # noqa: E402
from app.settings import CONFIG, lab_path  # noqa: E402

SOURCE = ROOT / "lab07" / "checkpoints" / "teacher_baseline.pth"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.manual_seed(CONFIG["seed"])
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((MEAN,), (STD,))])
    test = datasets.FashionMNIST(str(ROOT / "data"), train=False, download=False, transform=transform)
    train = datasets.FashionMNIST(str(ROOT / "data"), train=True, download=False)
    assert list(test.classes) == CLASS_NAMES, "class mapping differs from torchvision"

    # 1. model artifact (exact copy)
    target = lab_path(CONFIG["model"]["artifact"])
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SOURCE, target)
    assert sha256(target) == sha256(SOURCE)

    # original model for reference predictions
    original = Lab7OversizedCNN()
    original.load_state_dict(torch.load(SOURCE, map_location="cpu"), strict=True)
    original.eval()

    # 3. regression fixture: fixed 1,000 test images (seed 42)
    generator = torch.Generator().manual_seed(CONFIG["seed"])
    indices = torch.randperm(len(test), generator=generator)[:CONFIG["regression"]["num_images"]].numpy()
    raw = test.data[indices].numpy().astype(np.uint8)            # [1000, 28, 28] original pixels
    labels = test.targets[indices].numpy().astype(np.int64)
    reference_inputs = torch.stack([test[int(i)][0] for i in indices])   # torchvision preprocessing
    with torch.inference_mode():
        reference_probs = torch.softmax(original(reference_inputs), dim=1).numpy().astype(np.float32)
    fixture = lab_path(CONFIG["regression"]["fixture"])
    fixture.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fixture, images_uint8=raw, labels=labels, indices=indices.astype(np.int64),
                        original_probabilities=reference_probs,
                        torchvision_normalized_first5=reference_inputs[:5, 0].numpy().astype(np.float32))
    fixture_accuracy = float((reference_probs.argmax(1) == labels).mean())

    # 4. drift reference: 5,000 random training images, per-image mean/std (normalized units)
    ref_count = CONFIG["monitoring"]["reference_images"]
    ref_idx = torch.randperm(len(train), generator=torch.Generator().manual_seed(CONFIG["seed"]))[:ref_count].numpy()
    ref_images = (train.data[ref_idx].numpy().astype(np.float32) / 255.0 - MEAN) / STD
    reference = lab_path(CONFIG["monitoring"]["reference_file"])
    reference.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(reference, mean=ref_images.mean(axis=(1, 2)).astype(np.float32),
                        std=ref_images.std(axis=(1, 2)).astype(np.float32), indices=ref_idx.astype(np.int64))

    # full-test-set accuracy of the copied artifact (reproduces Lab 8)
    loader = torch.utils.data.DataLoader(test, batch_size=500, shuffle=False)
    deployed = Lab7OversizedCNN()
    deployed.load_state_dict(torch.load(target, map_location="cpu"), strict=True)
    deployed.eval()
    correct = 0
    with torch.inference_mode():
        for images, y in loader:
            correct += int((deployed(images).argmax(1) == y).sum())
    full_accuracy = correct / len(test)

    lab8 = CONFIG["regression"]["lab8_accuracy"]
    card = {
        "name": CONFIG["model"]["name"],
        "version": CONFIG["model"]["version"],
        "architecture": "OversizedCNN (3x Conv2d+ReLU+MaxPool, AdaptiveAvgPool 4x4, Linear 2048-448-10)",
        "parameters": sum(p.numel() for p in deployed.parameters()),
        "framework": f"PyTorch {torch.__version__}, FP32, CPU",
        "artifact": CONFIG["model"]["artifact"],
        "artifact_sha256": sha256(target),
        "provenance": {
            "source_checkpoint": "lab07/checkpoints/teacher_baseline.pth",
            "source_sha256": sha256(SOURCE),
            "trained_in": "Lab 7 (lab07/src/train_baseline.py): 5 epochs, batch 128, Adam lr 1e-3, seed 42, 55k/5k split",
            "lab8_variant": "Baseline (lab08/results/final_comparison.csv)",
            "lab9": "same model benchmarked offline in Lab 9",
        },
        "metrics": {
            "lab8_recorded_test_accuracy": lab8,
            "reproduced_test_accuracy_10000": full_accuracy,
            "regression_fixture_accuracy_1000_original_model": fixture_accuracy,
            "regression_threshold": round(lab8 - CONFIG["regression"]["margin"], 4),
        },
        "input_schema": {
            "format": "JSON object {\"image\": [[28 floats] x 28 rows]}",
            "shape": [28, 28], "channels": 1, "dtype": "float32",
            "normalization": f"(pixel / 255 - {MEAN}) / {STD}  (ToTensor + Normalize, as in Labs 7-9)",
            "valid_range": [(0 - MEAN) / STD, (1 - MEAN) / STD],
            "finite_values_only": True,
        },
        "output_schema": {
            "probabilities": "10 floats in [0, 1] summing to 1 (softmax), index = class id",
            "predicted_class": "int 0-9 (argmax)", "predicted_label": "class name",
            "confidence": "probability of the predicted class",
            "class_names": CLASS_NAMES,
        },
        "intended_use": "Teaching prototype: 28x28 grayscale clothing images similar to Fashion-MNIST.",
        "limitations": "Not validated on real photographs; inputs outside the Fashion-MNIST distribution are flagged by drift monitoring, not rejected.",
    }
    lab_path(CONFIG["model"]["card"]).write_text(json.dumps(card, indent=4), encoding="utf-8")
    print(f"model copied (sha256 identical), full test accuracy {full_accuracy:.4f}, "
          f"fixture accuracy {fixture_accuracy:.4f} ({int(fixture_accuracy * 1000)}/1000), "
          f"threshold {card['metrics']['regression_threshold']}")
    print(f"fixture {fixture.stat().st_size / 1024:.0f} KB, reference {reference.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
