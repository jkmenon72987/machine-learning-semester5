"""
Input contract and preprocessing for the inference service.

Input schema (what a client sends):
    one grayscale image, 28 x 28 float values, ALREADY NORMALIZED exactly as in
    Labs 7-9:  normalized = (pixel / 255 - 0.2860) / 0.3530
    so every value must be finite and lie in
        [(0 - 0.2860) / 0.3530, (1 - 0.2860) / 0.3530] = [-0.81020, 2.02266]
    (plus a 1e-4 tolerance for float rounding in JSON).

Nothing is silently corrected: an input that breaks the contract is rejected
with an InputValidationError, which the API turns into HTTP 400.

`normalize_pixels` is the reference implementation clients should use to turn
raw 8-bit pixels (0-255) or unit-range pixels (0-1) into the expected input.
"""

import hashlib

import numpy as np
import torch

from app.settings import CONFIG

_PRE = CONFIG["preprocessing"]
MEAN = float(_PRE["mean"])
STD = float(_PRE["std"])
HEIGHT = int(_PRE["height"])
WIDTH = int(_PRE["width"])
TOLERANCE = float(_PRE["range_tolerance"])
MIN_VALUE = (0.0 - MEAN) / STD
MAX_VALUE = (1.0 - MEAN) / STD


class InputValidationError(ValueError):
    """The request breaks the input contract (-> HTTP 400)."""


def normalize_pixels(pixels, scale=255.0):
    """Raw pixels (0..scale) -> normalized float32 array, identical to ToTensor + Normalize."""
    array = np.asarray(pixels, dtype=np.float32) / np.float32(scale)
    return ((array - np.float32(MEAN)) / np.float32(STD)).astype(np.float32)


def validate_image(image):
    """Check shape, numeric type, finiteness and range. Returns a float32 [28, 28] array."""
    if image is None:
        raise InputValidationError("missing 'image': expected a 28 x 28 array of normalized floats")
    if not isinstance(image, (list, tuple, np.ndarray)):
        raise InputValidationError("'image' must be a 28 x 28 array (list of 28 rows)")
    if not isinstance(image, np.ndarray):
        if len(image) != HEIGHT:
            raise InputValidationError(f"'image' must have {HEIGHT} rows, got {len(image)}")
        for index, row in enumerate(image):
            if not isinstance(row, (list, tuple)):
                raise InputValidationError(f"row {index} must be a list of {WIDTH} numbers")
            if len(row) != WIDTH:
                raise InputValidationError(f"row {index} must have {WIDTH} values, got {len(row)}")
            for value in row:
                # bool is a subclass of int in Python; it is not a valid pixel value
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise InputValidationError(
                        f"row {index} contains a non-numeric value of type {type(value).__name__}")
    array = np.asarray(image, dtype=np.float32) if not isinstance(image, np.ndarray) else image
    if array.shape != (HEIGHT, WIDTH):
        raise InputValidationError(f"'image' must have shape [{HEIGHT}, {WIDTH}], got {list(array.shape)}")
    if not np.issubdtype(array.dtype, np.number):
        raise InputValidationError("'image' must contain numbers")
    array = array.astype(np.float32, copy=False)
    if not np.all(np.isfinite(array)):
        raise InputValidationError("'image' contains NaN or infinite values")
    low, high = float(array.min()), float(array.max())
    if low < MIN_VALUE - TOLERANCE or high > MAX_VALUE + TOLERANCE:
        raise InputValidationError(
            f"values must be normalized pixels in [{MIN_VALUE:.5f}, {MAX_VALUE:.5f}] "
            f"(i.e. (pixel/255 - {MEAN}) / {STD}); got min {low:.5f}, max {high:.5f}")
    return array


def to_tensor(array):
    """float32 [28, 28] -> model input tensor [1, 1, 28, 28]."""
    return torch.from_numpy(np.ascontiguousarray(array, dtype=np.float32)).reshape(1, 1, HEIGHT, WIDTH)


def preprocess(image):
    """Full request path: validate, then convert to the model's tensor format."""
    return to_tensor(validate_image(image))


def input_hash(array):
    """SHA-256 of the validated float32 image bytes (used in request logs, never the raw image)."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.float32).tobytes()).hexdigest()


def input_summary(array):
    """Per-image statistics logged for drift monitoring (in normalized units)."""
    return {"mean": float(array.mean()), "std": float(array.std())}
