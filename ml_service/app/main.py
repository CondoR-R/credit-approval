"""ML-сервис инференса модели одобрения кредита.

Отдельный контейнер/процесс, который:
- загружает обученный пайплайн (model/*.pkl) и порог (model/decision_threshold.json);
- принимает канонический payload анкеты;
- выполняет prepare_inference() + predict_proba() и возвращает вероятность/решение.

Бэкенд обращается к этому сервису по HTTP, поэтому ML-зависимости (sklearn/pandas/joblib)
изолированы от API-слоя.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .ml import ModelArtifactsError, PredictionError, load_artifacts, predict_payload
from .schemas import ErrorResponse, PredictRequest, PredictResponse

logger = logging.getLogger("credit_approval_ml")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружаем модель при старте, чтобы проблемы с артефактами были видны сразу."""
    try:
        artifacts = load_artifacts()
        logger.info(
            "ML model loaded: name=%s threshold=%.4f path=%s",
            artifacts.get("model_name"),
            artifacts["threshold"],
            artifacts["model_path"],
        )
    except ModelArtifactsError as exc:
        logger.error("ML artifacts are not ready: %s", exc)
    yield


app = FastAPI(
    title="Credit Approval ML Service",
    version="1.0.0",
    description="Внутренний сервис инференса модели кредитного скоринга.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    errors = exc.errors()
    first = errors[0] if errors else {"msg": "Некорректный запрос"}
    loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    msg = first.get("msg", "Некорректный запрос")
    detail = f"{loc}: {msg}" if loc else msg
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(detail=detail, error_type="validation_error", fields={"errors": errors}).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled ML service error: %s", exc)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(detail="Внутренняя ошибка ML-сервиса.", error_type="internal_error").model_dump(),
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Проверка готовности модели."""
    try:
        artifacts = load_artifacts()
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": artifacts.get("model_name"),
            "threshold": artifacts.get("threshold"),
        }
    except ModelArtifactsError as exc:
        return {"status": "degraded", "model_loaded": False, "error": str(exc)}


@app.post(
    "/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    },
)
def predict(request: PredictRequest):
    """Инференс модели по анкете."""
    try:
        result = predict_payload(request.model_dump())
        return PredictResponse(**result)
    except ValueError as exc:
        # Ошибки подготовки данных (data_prep) — некорректные доменные значения.
        return JSONResponse(status_code=400, content=ErrorResponse(detail=str(exc), error_type="invalid_input").model_dump())
    except ModelArtifactsError as exc:
        logger.error("ML artifact error: %s", exc)
        return JSONResponse(status_code=503, content=ErrorResponse(detail=str(exc), error_type="model_not_ready").model_dump())
    except PredictionError as exc:
        logger.exception("ML prediction error: %s", exc)
        return JSONResponse(status_code=500, content=ErrorResponse(detail=str(exc), error_type="prediction_error").model_dump())
