"""
Model definition and loading for the deployed Fashion-MNIST classifier.

The architecture is an exact copy of `OversizedCNN` from lab07/src/models.py
(the Lab 7 teacher, used as the "Baseline" variant in Lab 8 and benchmarked in
Lab 9). It is copied, not imported, so that the service is self-contained and
can run without the rest of the repository. tests/test_model.py checks that
it produces identical outputs to the original Lab 7 class.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class OversizedCNN(nn.Module):
    """Fashion-MNIST CNN (1,015,114 parameters). Input [N, 1, 28, 28] -> logits [N, 10]."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 448), nn.ReLU(),
            nn.Linear(448, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ModelLoadError(RuntimeError):
    """Raised when the model artifact is missing, corrupted or incompatible."""


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(path, expected_sha256=None):
    """Load the artifact into OversizedCNN in eval mode, verifying its checksum."""
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(f"model artifact not found: {path.name}")
    if expected_sha256 and sha256_of(path) != expected_sha256:
        raise ModelLoadError("model artifact checksum does not match the model card")
    try:
        state = torch.load(path, map_location="cpu")
        model = OversizedCNN()
        model.load_state_dict(state, strict=True)
    except Exception as error:  # corrupted file or wrong architecture
        raise ModelLoadError(f"model artifact could not be loaded: {type(error).__name__}") from error
    return model.eval()


def load_model_card(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def predict_proba(model, batch):
    """Class probabilities for a [N, 1, 28, 28] float32 tensor (softmax of the logits)."""
    with torch.inference_mode():
        return torch.softmax(model(batch), dim=1)
