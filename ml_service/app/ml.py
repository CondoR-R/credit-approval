"""Загрузка модели и инференс для ML-сервиса."""

from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

# В контейнере/локально: корень проекта или /app
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = Path(os.environ.get("MODEL_DIR", str(PROJECT_ROOT / "model")))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(MODEL_DIR / "credit_default_model.pkl")))
THRESHOLD_PATH = Path(os.environ.get("THRESHOLD_PATH", str(MODEL_DIR / "decision_threshold.json")))

# data_prep.py лежит в utils/ (или в корне)
for _candidate in (PROJECT_ROOT, PROJECT_ROOT / "utils", Path("/app"), Path("/app/utils")):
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


def _load_threshold(path: Path = THRESHOLD_PATH) -> float:
    if not path.exists():
        return 0.5
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelArtifactsError(f"Не удалось прочитать файл порога: {path}") from exc
    threshold = payload.get("threshold")
    if not isinstance(threshold, (int, float)) or not (0.0 <= float(threshold) <= 1.0):
        raise ModelArtifactsError(f"Некорректное значение threshold в {path}")
    return float(threshold)


@lru_cache(maxsize=1)
def load_artifacts(model_path: Path = MODEL_PATH, threshold_path: Path = THRESHOLD_PATH) -> dict[str, Any]:
    """Загружает модель и параметры один раз и кэширует."""
    if not model_path.exists():
        raise ModelArtifactsError(f"Файл модели не найден: {model_path}")

    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ModelArtifactsError(f"Не удалось загрузить модель из {model_path}: {exc}") from exc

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
        "model_path": str(model_path),
        "threshold_path": str(threshold_path),
    }


def prepare_features(payload: dict[str, Any], clip_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Преобразует анкету в признаки модели (общий data_prep)."""
    try:
        features = dp.prepare_inference(payload, clip_bounds)
    except ValueError:
        raise
    except KeyError as exc:
        raise PredictionError(f"Отсутствует обязательное поле: {exc.args[0]}") from exc
    except Exception as exc:
        raise PredictionError(f"Ошибка подготовки данных: {exc}") from exc
    if not isinstance(features, pd.DataFrame) or features.empty:
        raise PredictionError("Подготовка данных не вернула признаки для предсказания.")
    return features


def predict_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Полный цикл инференса."""
    artifacts = load_artifacts()
    features = prepare_features(payload, artifacts["clip_bounds"])
    try:
        proba = artifacts["model"].predict_proba(features)
        default_probability = float(proba[0][1])
    except Exception as exc:
        raise PredictionError(f"Ошибка при вычислении предсказания модели: {exc}") from exc

    if not (0.0 <= default_probability <= 1.0):
        raise PredictionError("Модель вернула некорректную вероятность вне диапазона [0, 1].")

    threshold = float(artifacts["threshold"])
    return {
        "decision": "reject" if default_probability >= threshold else "approve",
        "default_probability": default_probability,
        "threshold": threshold,
        "model_name": artifacts.get("model_name"),
    }
