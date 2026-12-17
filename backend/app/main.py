"""FastAPI-сервис предсказания одобрения кредита.

Эндпоинт:
- POST /predict — принимает данные анкеты, возвращает решение и вероятность дефолта.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .ml import ModelArtifactsError, PredictionError, load_artifacts, predict_payload
from .schemas import ErrorResponse, PredictRequest, PredictionResult

logger = logging.getLogger("credit_approval_api")
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загружаем модель при старте приложения, чтобы ошибки конфигурации проявились сразу."""
    try:
        artifacts = load_artifacts()
        logger.info(
            "Model service ready: name=%s threshold=%s mode=%s url=%s",
            artifacts.get("model_name"),
            artifacts.get("threshold"),
            artifacts.get("mode"),
            artifacts.get("ml_service_url") or artifacts.get("model_path"),
        )
    except ModelArtifactsError as exc:
        # Не падаем на старте: отдаём понятную ошибку на /predict.
        logger.error("Model artifacts are not ready: %s", exc)
    yield


app = FastAPI(
    title="Credit Approval API",
    version="1.0.0",
    description="Сервис предсказания одобрения кредита по анкете клиента.",
    lifespan=lifespan,
)

# CORS нужен, чтобы фронтенд (другой origin/локальный файл/статик-сервер) мог вызывать API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Преобразуем ошибки валидации запроса в единый формат."""
    errors = exc.errors()
    first = errors[0] if errors else {"msg": "Некорректный запрос"}
    loc = ".".join(str(x) for x in first.get("loc", []) if x != "body")
    msg = first.get("msg", "Некорректный запрос")
    detail = f"{loc}: {msg}" if loc else msg
    return JSONResponse(
        status_code=422,
        content=ErrorResponse(
            detail=detail,
            error_type="validation_error",
            fields={"errors": errors},
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Последний рубеж: не отдаём стек трейс клиенту."""
    logger.exception("Unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            detail="Внутренняя ошибка сервиса. Попробуйте позже.",
            error_type="internal_error",
        ).model_dump(),
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Проверка состояния сервиса и наличия модели."""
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


def run_prediction(payload: dict[str, Any]) -> dict[str, Any]:
    """Тонкая обёртка: подготовка данных + предсказание модели."""
    # Вся бизнес-логика вынесена в ml.predict_payload (внутри: prepare_features + model.predict_proba).
    return predict_payload(payload)


@app.post(
    "/predict",
    response_model=PredictionResult,
    responses={
        400: {"model": ErrorResponse, "description": "Ошибка бизнес-валидации входных данных"},
        422: {"model": ErrorResponse, "description": "Ошибка схемы запроса"},
        500: {"model": ErrorResponse, "description": "Внутренняя ошибка"},
        503: {"model": ErrorResponse, "description": "Модель не готова"},
    },
)
def predict(request: PredictRequest):
    """Предсказывает решение по кредитной заявке."""
    payload = request.model_dump()

    try:
        result = run_prediction(payload)
        return PredictionResult(**result)
    except ValueError as exc:
        # Доменные ошибки из data_prep (диапазоны/некорректные значения) — 400.
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                detail=str(exc),
                error_type="invalid_input",
            ).model_dump(),
        )
    except ModelArtifactsError as exc:
        # Модель не загружена/битая/нет clip_bounds/порога — 503.
        logger.error("Model artifact error: %s", exc)
        return JSONResponse(
            status_code=503,
            content=ErrorResponse(
                detail=str(exc),
                error_type="model_not_ready",
            ).model_dump(),
        )
    except PredictionError as exc:
        logger.exception("Prediction error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail=str(exc),
                error_type="prediction_error",
            ).model_dump(),
        )
