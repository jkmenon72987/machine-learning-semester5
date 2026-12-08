"""Request / response schemas (shown in the Swagger UI at /docs)."""

from typing import List, Union

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt

from app.preprocessing import MAX_VALUE, MEAN, MIN_VALUE, STD

# A complete, valid example: an all-background image (pixel value 0 everywhere).
_EXAMPLE_IMAGE = [[round(MIN_VALUE, 5)] * 28 for _ in range(28)]

# Strict numbers: JSON strings such as "0.5" or booleans are rejected, not coerced.
Number = Union[StrictFloat, StrictInt]


class PredictRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"image": _EXAMPLE_IMAGE}]})

    image: List[List[Number]] = Field(
        ...,
        description=(f"One 28 x 28 grayscale image as 28 rows of 28 numbers, float32, normalized as "
                     f"(pixel / 255 - {MEAN}) / {STD}. Valid range [{MIN_VALUE:.5f}, {MAX_VALUE:.5f}]. "
                     "NaN and infinity are rejected."),
    )


class PredictResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), json_schema_extra={"examples": [{
        "request_id": "3f2b0c1e9a0d4f6c8b7e5a4d3c2b1a09",
        "predicted_class": 9, "predicted_label": "Ankle boot", "confidence": 0.9731,
        "probabilities": [0.0001, 0.0, 0.0002, 0.0001, 0.0001, 0.0175, 0.0003, 0.0081, 0.0005, 0.9731],
        "model_version": "1.0.0"}]})

    request_id: str
    predicted_class: int = Field(..., ge=0, le=9, description="argmax class id")
    predicted_label: str
    confidence: float = Field(..., ge=0.0, le=1.0, description="probability of the predicted class")
    probabilities: List[float] = Field(..., min_length=10, max_length=10,
                                       description="softmax probabilities for the 10 classes, sum = 1")
    model_version: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str = Field(..., description="'ok' or 'unavailable'")
    model_loaded: bool
    ready: bool
    model_name: str
    model_version: str


class ErrorResponse(BaseModel):
    detail: str
    errors: list = []
