"""Pydantic-схемы запроса/ответа для API предсказания одобрения кредита."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Данные анкеты клиента.

    Поля соответствуют каноническому контракту data_prep.form_to_canonical().
    Для пенсионеров/безработных experience_years можно не передавать.
    """

    model_config = ConfigDict(extra="forbid")  # лишние поля -> понятная ошибка 422

    annual_income: float = Field(..., gt=0, description="Годовой доход")
    credit_amount: float = Field(..., gt=0, description="Сумма кредита")
    monthly_payment: float = Field(..., gt=0, description="Ежемесячный платёж")
    age_years: float = Field(..., ge=18, le=100, description="Возраст, полных лет")
    experience_years: float | None = Field(
        None,
        ge=0,
        le=80,
        description="Стаж, лет (необязателен для пенсионера/безработного)",
    )
    income_type: str = Field(..., description="Тип занятости (русская подпись или значение датасета)")
    education: str = Field(..., description="Образование")
    family_status: str = Field(..., description="Семейное положение")
    children_count: int = Field(..., ge=0, le=20, description="Количество детей")
    own_realty: bool | int | str = Field(..., description="Есть недвижимость (да/нет)")
    own_car: bool | int | str = Field(..., description="Есть автомобиль (да/нет)")


class PredictionResult(BaseModel):
    """Результат предсказания модели."""

    decision: Literal["approve", "reject"]
    default_probability: float = Field(..., ge=0, le=1, description="Вероятность дефолта (класс 1)")
    threshold: float = Field(..., ge=0, le=1, description="Порог принятия решения")
    model_name: str | None = None


class ErrorResponse(BaseModel):
    """Единый формат ошибки API."""

    detail: str
    error_type: str
    fields: dict[str, Any] | None = None
