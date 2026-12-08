"""Shared pytest fixtures. Tests use only files inside lab10/ (no network, no dataset download)."""

import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import create_app  # noqa: E402
from app.preprocessing import normalize_pixels  # noqa: E402
from app.settings import CONFIG, lab_path  # noqa: E402


@pytest.fixture(scope="session")
def regression_data():
    data = np.load(lab_path(CONFIG["regression"]["fixture"]))
    return {key: data[key] for key in data.files}


@pytest.fixture(scope="session")
def valid_image(regression_data):
    """A real Fashion-MNIST test image, normalized exactly like the training pipeline."""
    return normalize_pixels(regression_data["images_uint8"][0]).tolist()


@pytest.fixture
def log_path(tmp_path):
    return tmp_path / "requests.jsonl"


@pytest.fixture
def client(log_path):
    """TestClient around a fresh app (the lifespan loads the model once)."""
    with TestClient(create_app(log_path=log_path)) as test_client:
        yield test_client
