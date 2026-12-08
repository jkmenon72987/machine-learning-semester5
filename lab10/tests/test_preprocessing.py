"""Task 3A - preprocessing unit tests (input contract)."""

import math

import numpy as np
import pytest
import torch

from app.preprocessing import (MAX_VALUE, MEAN, MIN_VALUE, STD, TOLERANCE, InputValidationError, input_hash,
                               input_summary, normalize_pixels, preprocess, to_tensor, validate_image)


def test_normalization_constants_match_training_pipeline():
    assert (MEAN, STD) == (0.2860, 0.3530)
    assert MIN_VALUE == pytest.approx(-0.810198, abs=1e-6)
    assert MAX_VALUE == pytest.approx(2.022663, abs=1e-6)


def test_normalize_pixels_identical_to_torchvision(regression_data):
    """The service's normalization reproduces ToTensor() + Normalize() used in training."""
    ours = normalize_pixels(regression_data["images_uint8"][:5])
    reference = regression_data["torchvision_normalized_first5"]
    assert ours.dtype == np.float32
    assert np.abs(ours - reference).max() < 1e-6


def test_normalize_pixel_extremes():
    assert normalize_pixels([[0]])[0, 0] == pytest.approx(MIN_VALUE, abs=1e-6)
    assert normalize_pixels([[255]])[0, 0] == pytest.approx(MAX_VALUE, abs=1e-6)
    assert normalize_pixels([[1.0]], scale=1.0)[0, 0] == pytest.approx(MAX_VALUE, abs=1e-6)


def test_valid_image_returns_float32_28x28(valid_image):
    array = validate_image(valid_image)
    assert array.shape == (28, 28) and array.dtype == np.float32


def test_tensor_shape_and_dtype(valid_image):
    tensor = preprocess(valid_image)
    assert tuple(tensor.shape) == (1, 1, 28, 28)
    assert tensor.dtype == torch.float32
    assert torch.allclose(tensor[0, 0], torch.tensor(valid_image, dtype=torch.float32))


def test_to_tensor_accepts_numpy():
    tensor = to_tensor(np.zeros((28, 28), dtype=np.float32))
    assert tuple(tensor.shape) == (1, 1, 28, 28)


@pytest.mark.parametrize("bad, message", [
    ([[0.0] * 28] * 27, "28 rows"),
    ([[0.0] * 28] * 29, "28 rows"),
    ([[0.0] * 27] * 28, "28 values"),
    ([[0.0] * 29] * 28, "28 values"),
    ([0.0] * 784, "28 rows, got 784"),
    ([], "28 rows"),
])
def test_invalid_shapes_rejected(bad, message):
    with pytest.raises(InputValidationError, match=message):
        validate_image(bad)


@pytest.mark.parametrize("shape", [(28,), (1, 28, 28), (28, 27), (784,)])
def test_invalid_numpy_shapes_rejected(shape):
    with pytest.raises(InputValidationError, match="shape"):
        validate_image(np.zeros(shape, dtype=np.float32))


@pytest.mark.parametrize("value", [MAX_VALUE + 0.01, MIN_VALUE - 0.01, 255.0, -5.0, 1e6])
def test_out_of_range_rejected(value):
    image = [[0.0] * 28 for _ in range(28)]
    image[5][5] = value
    with pytest.raises(InputValidationError, match="normalized pixels"):
        validate_image(image)


def test_values_within_tolerance_accepted():
    image = [[MIN_VALUE - TOLERANCE / 2] * 28 for _ in range(27)] + [[MAX_VALUE + TOLERANCE / 2] * 28]
    assert validate_image(image).shape == (28, 28)


def test_raw_0_255_pixels_rejected():
    """Clients that forget normalization and send raw 0-255 pixels get a 400, not a silent misprediction.
    (Limitation: un-normalized 0-1 pixels fall inside the valid range and cannot be detected this way.)"""
    with pytest.raises(InputValidationError):
        validate_image([[255.0] * 28] * 28)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_rejected(value):
    image = [[0.0] * 28 for _ in range(28)]
    image[0][0] = value
    with pytest.raises(InputValidationError, match="NaN or infinite"):
        validate_image(image)


@pytest.mark.parametrize("value", ["0.5", None, True, [0.1]])
def test_non_numeric_rejected(value):
    image = [[0.0] * 28 for _ in range(28)]
    image[2][2] = value
    with pytest.raises(InputValidationError):
        validate_image(image)


@pytest.mark.parametrize("bad", [None, "image", 3.0, {"a": 1}])
def test_wrong_container_rejected(bad):
    with pytest.raises(InputValidationError):
        validate_image(bad)


def test_input_hash_and_summary(valid_image):
    array = validate_image(valid_image)
    assert input_hash(array) == input_hash(array.copy())
    other = array.copy()
    other[0, 0] = MAX_VALUE
    assert input_hash(array) != input_hash(other)
    summary = input_summary(array)
    assert summary["mean"] == pytest.approx(float(array.mean()))
    assert summary["std"] == pytest.approx(float(array.std()))
