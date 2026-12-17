"""Схемы ML-сервиса инференса."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Вход анкеты для инференса (канонический контракт data_prep)."""

    model_config = ConfigDict(extra="forbid")

    annual_income: float = Field(..., gt=0)
    credit_amount: float = Field(..., gt=0)
    monthly_payment: float = Field(..., gt=0)
    age_years: float = Field(..., ge=18, le=100)
    experience_years: float | None = Field(None, ge=0, le=80)
    income_type: str
    education: str
    family_status: str
    children_count: int = Field(..., ge=0, le=20)
    own_realty: bool | int | str
    own_car: bool | int | str


class PredictResponse(BaseModel):
    """Результат инференса."""

    decision: Literal["approve", "reject"]
    default_probability: float = Field(..., ge=0, le=1)
    threshold: float = Field(..., ge=0, le=1)
    model_name: str | None = None


class ErrorResponse(BaseModel):
    """Единый формат ошибки."""

    detail: str
    error_type: str
    fields: dict[str, Any] | None = None
