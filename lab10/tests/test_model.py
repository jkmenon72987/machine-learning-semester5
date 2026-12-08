"""Model artifact tests: provenance, reproduction of the original model, loading failures."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from app.model import ModelLoadError, OversizedCNN, load_model, load_model_card, predict_proba, sha256_of
from app.preprocessing import normalize_pixels
from app.settings import MODEL_CARD_PATH, MODEL_PATH

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def model():
    return load_model(MODEL_PATH, expected_sha256=load_model_card(MODEL_CARD_PATH)["artifact_sha256"])


def test_artifact_checksum_matches_model_card():
    card = load_model_card(MODEL_CARD_PATH)
    assert sha256_of(MODEL_PATH) == card["artifact_sha256"] == card["provenance"]["source_sha256"]


def test_model_in_eval_mode_with_expected_size(model):
    assert not model.training
    assert sum(p.numel() for p in model.parameters()) == 1_015_114


def test_deployed_model_reproduces_original_predictions(model, regression_data):
    """Same predictions as the original Lab 7/8 model (probabilities stored in the fixture)."""
    inputs = torch.from_numpy(normalize_pixels(regression_data["images_uint8"])).unsqueeze(1)
    probabilities = predict_proba(model, inputs).numpy()
    original = regression_data["original_probabilities"]
    assert (probabilities.argmax(1) == original.argmax(1)).all()
    assert np.abs(probabilities - original).max() < 1e-5


@pytest.mark.skipif(not (ROOT / "lab07" / "src" / "models.py").exists(), reason="lab07 source not available")
def test_architecture_identical_to_lab07_class():
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "lab07" / "src"))
    from models import OversizedCNN as Original
    original, copy = Original().eval(), OversizedCNN().eval()
    copy.load_state_dict(original.state_dict(), strict=True)
    x = torch.randn(4, 1, 28, 28)
    with torch.inference_mode():
        assert torch.equal(original(x), copy(x))


def test_missing_artifact_raises(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "missing.pth")


def test_checksum_mismatch_raises():
    with pytest.raises(ModelLoadError, match="checksum"):
        load_model(MODEL_PATH, expected_sha256="0" * 64)


def test_corrupted_artifact_raises(tmp_path):
    broken = tmp_path / "broken.pth"
    broken.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelLoadError, match="could not be loaded"):
        load_model(broken)


def test_incompatible_architecture_raises(tmp_path):
    wrong = tmp_path / "wrong.pth"
    torch.save(torch.nn.Linear(4, 2).state_dict(), wrong)
    with pytest.raises(ModelLoadError):
        load_model(wrong)
