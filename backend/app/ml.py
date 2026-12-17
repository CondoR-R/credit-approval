"""Клиент ML-сервиса для backend API.

Backend не содержит ML-зависимостей (sklearn/pandas/joblib). Он валидирует HTTP-запрос
и проксирует анкету в отдельный ML-сервис, где выполняется подготовка признаков и инференс.

Для локального запуска без Docker можно не задавать ML_SERVICE_URL — тогда будет попытка
локального инференса (требует ML-зависимости и доступ к model/).
"""

from __future__ import annotations

import os
from typing import Any

import httpx

ML_SERVICE_URL = os.getenv("ML_SERVICE_URL", "").rstrip("/")
ML_SERVICE_TIMEOUT = float(os.getenv("ML_SERVICE_TIMEOUT", "30"))


class ModelArtifactsError(RuntimeError):
    """Ошибка загрузки/доступности модели/ML-сервиса."""


class PredictionError(RuntimeError):
    """Ошибка при подготовке данных или инференсе."""


def _post_to_ml_service(payload: dict[str, Any]) -> dict[str, Any]:
    """Вызов ML-сервиса по HTTP."""
    url = f"{ML_SERVICE_URL}/predict"
    try:
        response = httpx.post(url, json=payload, timeout=ML_SERVICE_TIMEOUT)
    except httpx.TimeoutException as exc:
        raise PredictionError("ML-сервис не ответил вовремя.") from exc
    except httpx.HTTPError as exc:
        raise ModelArtifactsError(f"ML-сервис недоступен: {exc}") from exc

    # Пробуем разобрать JSON даже для ошибок.
    data: dict[str, Any]
    try:
        data = response.json()
    except ValueError:
        data = {"detail": response.text or "Пустой ответ ML-сервиса", "error_type": "ml_bad_response"}

    if response.status_code >= 400:
        detail = data.get("detail", "Ошибка ML-сервиса")
        if isinstance(detail, dict):
            detail = detail.get("detail", str(detail))
        error_type = data.get("error_type", "ml_error")
        if response.status_code in (400, 422):
            raise ValueError(str(detail))
        if response.status_code == 503 or error_type == "model_not_ready":
            raise ModelArtifactsError(str(detail))
        raise PredictionError(str(detail))

    return data


def load_artifacts() -> dict[str, Any]:
    """Проверка готовности ML-части.

    В Docker-режиме проверяем /health ML-сервиса. В локальном режиме — загружаем артефакты.
    """
    if ML_SERVICE_URL:
        try:
            response = httpx.get(f"{ML_SERVICE_URL}/health", timeout=ML_SERVICE_TIMEOUT)
            data = response.json()
        except Exception as exc:
            raise ModelArtifactsError(f"ML-сервис недоступен: {exc}") from exc
        if not data.get("model_loaded"):
            raise ModelArtifactsError(data.get("error") or "ML-сервис не готов (модель не загружена).")
        return {
            "model_name": data.get("model_name"),
            "threshold": data.get("threshold"),
            "model_loaded": True,
            "mode": "remote",
            "ml_service_url": ML_SERVICE_URL,
        }

    # Локальный fallback (для запуска без docker-compose): требует ML-зависимости.
    from .ml_local import load_local_artifacts  # lazy import

    artifacts = load_local_artifacts()
    artifacts["mode"] = "local"
    return artifacts


def predict_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Предсказание: удалённо (через ML-сервис) или локально."""
    if ML_SERVICE_URL:
        return _post_to_ml_service(payload)

    from .ml_local import predict_payload_local  # lazy import

    return predict_payload_local(payload)
