"""Локальный ML-инференс (fallback для запуска backend без Docker/ML-сервиса).

Используется только когда ML_SERVICE_URL не задан. В этом режиме в окружении backend
должны быть установлены ML-зависимости (pandas/sklearn/joblib) и доступны model/ + utils/data_prep.py.
"""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "model")))
DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", str(MODEL_DIR / "credit_default_model.pkl")))
DEFAULT_THRESHOLD_PATH = Path(os.getenv("THRESHOLD_PATH", str(MODEL_DIR / "decision_threshold.json")))

for _candidate in (PROJECT_ROOT, PROJECT_ROOT / "utils"):
    if (_candidate / "data_prep.py").exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

try:
    import data_prep as dp  # type: ignore
except ModuleNotFoundError:  # pragma: no cover
    from utils import data_prep as dp  # type: ignore


class ModelArtifactsError(RuntimeError):
    """Ошибка загрузки/целостности артефактов модели."""


class PredictionError(RuntimeError):
    """Ошибка при подготовке данных или инференсе."""


def _load_threshold(path: Path = DEFAULT_THRESHOLD_PATH) -> float:
    if not path.exists():
        return 0.5
    payload = json.loads(path.read_text(encoding="utf-8"))
    threshold = payload.get("threshold")
    if not isinstance(threshold, (int, float)) or not (0.0 <= float(threshold) <= 1.0):
        raise ModelArtifactsError(f"Некорректное значение threshold в {path}")
    return float(threshold)


@lru_cache(maxsize=1)
def load_local_artifacts(model_path: Path = DEFAULT_MODEL_PATH, threshold_path: Path = DEFAULT_THRESHOLD_PATH) -> dict[str, Any]:
    if not model_path.exists():
        raise ModelArtifactsError(f"Файл модели не найден: {model_path}")
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        clip_bounds = bundle.get("clip_bounds")
        model_name = bundle.get("model_name")
    else:
        model = bundle
        clip_bounds = None
        model_name = type(model).__name__
    if clip_bounds is None:
        raise ModelArtifactsError("В артефакте модели отсутствует clip_bounds.")
    if not hasattr(model, "predict_proba"):
        raise ModelArtifactsError("Загруженный объект модели не поддерживает predict_proba().")
    return {
        "model": model,
        "clip_bounds": clip_bounds,
        "threshold": _load_threshold(threshold_path),
        "model_name": model_name,
    }


def predict_payload_local(payload: dict[str, Any]) -> dict[str, Any]:
    artifacts = load_local_artifacts()
    try:
        features = dp.prepare_inference(payload, artifacts["clip_bounds"])
    except ValueError:
        raise
    except Exception as exc:
        raise PredictionError(f"Ошибка подготовки данных: {exc}") from exc

    try:
        proba = artifacts["model"].predict_proba(features)
        default_probability = float(proba[0][1])
    except Exception as exc:
        raise PredictionError(f"Ошибка при вычислении предсказания модели: {exc}") from exc

    threshold = float(artifacts["threshold"])
    return {
        "decision": "reject" if default_probability >= threshold else "approve",
        "default_probability": default_probability,
        "threshold": threshold,
        "model_name": artifacts.get("model_name"),
    }
