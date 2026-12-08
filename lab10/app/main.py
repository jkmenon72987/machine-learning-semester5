"""
Lab 10 - Task 2: FastAPI inference service for the Fashion-MNIST CNN.

    GET  /health   - service and model readiness
    POST /predict  - {"image": 28 x 28 normalized floats} -> 10 class probabilities
    GET  /docs, /openapi.json - Swagger UI and OpenAPI schema

Design:
  * The model is loaded ONCE in the lifespan handler at start-up and kept in
    app.state; requests never reload it. Its checksum is verified against the
    model card.
  * If loading fails the service still starts, /health reports "unavailable"
    (HTTP 503) and /predict returns 503 - it never serves a broken model.
  * Every invalid request (bad JSON, missing field, wrong type, wrong shape,
    NaN/inf, out of range) returns HTTP 400 with a clear message.
  * Every request is logged to logs/requests.jsonl (Task 6).

Run:  python -m uvicorn app.main:app --port 8010    (from the lab10/ folder)
"""

import time
import uuid
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.model import CLASS_NAMES, ModelLoadError, load_model, load_model_card, predict_proba
from app.preprocessing import InputValidationError, input_hash, input_summary, to_tensor, validate_image
from app.request_logger import RequestLogger
from app.schemas import ErrorResponse, HealthResponse, PredictRequest, PredictResponse
from app.settings import CONFIG, MODEL_CARD_PATH, MODEL_PATH, REQUEST_LOG_PATH

MODEL_NAME = CONFIG["model"]["name"]
MODEL_VERSION = CONFIG["model"]["version"]


def create_app(model_path=MODEL_PATH, log_path=REQUEST_LOG_PATH, card_path=MODEL_CARD_PATH):
    """Application factory (tests create apps with other model/log paths)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = None
        app.state.load_error = None
        app.state.logger = RequestLogger(log_path)
        try:
            card = load_model_card(card_path)
            app.state.model = load_model(model_path, expected_sha256=card.get("artifact_sha256"))
        except (ModelLoadError, OSError, ValueError) as error:
            app.state.load_error = str(error)
        yield
        app.state.model = None

    app = FastAPI(
        title="Fashion-MNIST classifier",
        version=MODEL_VERSION,
        description=("Lab 10 inference service. Send one 28 x 28 grayscale image, normalized as in "
                     "training, and receive the probabilities of the 10 Fashion-MNIST classes."),
        lifespan=lifespan,
    )

    def log_failure(request_id, started, status, message):
        app.state.logger.log(request_id=request_id, endpoint="/predict", status=status, error=message,
                             input_hash=None, prediction=None, confidence=None,
                             latency_ms=round((time.perf_counter() - started) * 1000, 3))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        # FastAPI's default is 422; the lab requires clear 400 errors. Echoed inputs are removed.
        errors = [{"location": [str(part) for part in error.get("loc", [])], "message": error.get("msg"),
                   "type": error.get("type")} for error in exc.errors()]
        if any(error["type"] == "json_invalid" for error in errors):
            detail = "request body is not valid JSON"
        elif any(error["type"] == "missing" for error in errors):
            detail = "missing required field 'image'"
        else:
            detail = "'image' must be a 28 x 28 array of numbers (strings, booleans and nulls are not accepted)"
        if request.url.path == "/predict":
            log_failure(uuid.uuid4().hex, time.perf_counter(), 400, detail)
        return JSONResponse(status_code=400, content={"detail": detail, "errors": errors})

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    def health():
        loaded = app.state.model is not None
        body = HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded, ready=loaded,
                              model_name=MODEL_NAME, model_version=MODEL_VERSION)
        return JSONResponse(status_code=200 if loaded else 503, content=body.model_dump())

    @app.post("/predict", response_model=PredictResponse,
              responses={400: {"model": ErrorResponse, "description": "Invalid input"},
                         503: {"model": ErrorResponse, "description": "Model not loaded"}})
    def predict(request: PredictRequest):
        started = time.perf_counter()
        request_id = uuid.uuid4().hex
        if app.state.model is None:
            log_failure(request_id, started, 503, "model not loaded")
            return JSONResponse(status_code=503, content={"detail": "model not loaded", "errors": []})
        try:
            array = validate_image(request.image)
        except InputValidationError as error:
            log_failure(request_id, started, 400, str(error))
            return JSONResponse(status_code=400, content={"detail": str(error), "errors": []})

        inference_start = time.perf_counter()
        probabilities = predict_proba(app.state.model, to_tensor(array))[0].numpy().astype(np.float64)
        inference_ms = (time.perf_counter() - inference_start) * 1000
        predicted = int(probabilities.argmax())
        confidence = float(probabilities[predicted])
        latency_ms = (time.perf_counter() - started) * 1000

        summary = input_summary(array)
        app.state.logger.log(request_id=request_id, endpoint="/predict", status=200,
                             input_hash=input_hash(array), prediction=predicted,
                             predicted_label=CLASS_NAMES[predicted], confidence=round(confidence, 6),
                             latency_ms=round(latency_ms, 3), inference_ms=round(inference_ms, 3),
                             input_mean=round(summary["mean"], 6), input_std=round(summary["std"], 6))
        return PredictResponse(request_id=request_id, predicted_class=predicted,
                               predicted_label=CLASS_NAMES[predicted], confidence=confidence,
                               probabilities=probabilities.tolist(), model_version=MODEL_VERSION)

    return app


app = create_app()
