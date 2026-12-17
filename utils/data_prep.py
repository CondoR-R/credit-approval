"""
Подготовка данных.

ГЛАВНАЯ ИДЕЯ
------------
Есть два источника данных, и они выглядят по-разному:
  * сырой application_train.csv (для обучения): дни со знаком минус, коды Y/N, 122 колонки;
  * форма на сайте (для инференса): годы, русские подписи, всего 11 полей.

Чтобы модель на обучении и в проде видела ОДИНАКОВЫЕ признаки, оба источника сначала
приводятся к одной «канонической» таблице (11 понятных колонок, см. CANON_COLUMNS),
а дальше общая функция build_features() делает из неё признаки для модели.

    сырой CSV ──raw_to_canonical()──┐
                                    ├──> каноническая таблица ──build_features()──> X для модели
    форма сайта ─form_to_canonical()┘

Так расхождение между обучением и сервисом (train/serving skew) невозможно по построению:
весь код после «канонической таблицы» общий.

ТИПИЧНОЕ ИСПОЛЬЗОВАНИЕ
----------------------
    # обучение
    df_raw = pd.read_csv("data/raw/application_train.csv")
    X, y, clip_bounds = prepare_train(df_raw)
    # ... обучаем модель, сохраняем модель И clip_bounds (json) вместе ...

    # сервис (например, внутри FastAPI-эндпоинта)
    X_one = prepare_inference(payload_from_form, clip_bounds)
    proba_default = model.predict_proba(X_one)[:, 1]

Зависимости: только pandas и numpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# 1. КОНСТАНТЫ
# ----------------------------------------------------------------------------

DAYS_IN_YEAR = 365.25  # для перевода дней в годы

# «Ловушка» из EDA: так в датасете закодированы пенсионеры и безработные (нет стажа).
DAYS_EMPLOYED_ANOMALY = 365243

# Валюта. Суммы в датасете (AMT_*) обезличены, валюта не указана (медианный годовой доход
# ~147 тыс. условных единиц). Если пользователь вводит рубли/евро, суммы нужно привести
# к масштабу датасета, иначе модель увидит «миллиардеров». Подберите коэффициент сами
# (например, сравнив медианные доходы). 1.0 = форма уже в «единицах датасета».
FORM_TO_DATASET_CURRENCY = 1.0

# Допустимые значения категориальных признаков (как в датасете, по-английски).
# Фиксированный список нужен, чтобы у модели были одни и те же категории на обучении и в проде.
INCOME_TYPES = [
    "Working", "Commercial associate", "State servant", "Businessman",
    "Pensioner", "Unemployed", "Student", "Maternity leave",
]
EDUCATION_TYPES = [
    "Lower secondary", "Secondary / secondary special", "Incomplete higher",
    "Higher education", "Academic degree",
]
FAMILY_STATUSES = [
    "Married", "Single / not married", "Civil marriage", "Separated", "Widow",
]  # значение "Unknown" (2 строки в датасете) намеренно не включено -> станет NaN

# Типы занятости, у которых в датасете стаж закодирован аномалией 365243.
# Для формы используем то же правило, чтобы поведение совпадало с обучением.
NOT_WORKING_INCOME_TYPES = {"Pensioner", "Unemployed"}

# Русские подписи из формы -> значения датасета.
# Подписи можно менять под ваш фронтенд, главное, чтобы справа стояли значения из списков выше.
# Совет: Working и Commercial associate пользователю трудно различить; для MVP можно
# оставить в форме один пункт «Наёмный сотрудник» -> "Working".
INCOME_TYPE_RU = {
    "Наёмный сотрудник": "Working",
    "Сотрудник коммерческой компании": "Commercial associate",
    "Госслужащий": "State servant",
    "Предприниматель": "Businessman",
    "Пенсионер": "Pensioner",
    "Безработный": "Unemployed",
    "Студент": "Student",
    "В декрете": "Maternity leave",
}
EDUCATION_RU = {
    "Основное общее (9 классов)": "Lower secondary",
    "Среднее / среднее специальное": "Secondary / secondary special",
    "Неоконченное высшее": "Incomplete higher",
    "Высшее": "Higher education",
    "Учёная степень": "Academic degree",
}
FAMILY_STATUS_RU = {
    "Женат / замужем": "Married",
    "Не женат / не замужем": "Single / not married",
    "Гражданский брак": "Civil marriage",
    "Разведён(а)": "Separated",
    "Вдова / вдовец": "Widow",
}

# Каноническая таблица: что спрашиваем у пользователя (+ один служебный флаг).
CANON_COLUMNS = [
    "annual_income",      # годовой доход            <- AMT_INCOME_TOTAL
    "credit_amount",      # сумма кредита            <- AMT_CREDIT
    "monthly_payment",    # ежемесячный платёж       <- AMT_ANNUITY
    "age_years",          # возраст, лет             <- -DAYS_BIRTH / 365.25
    "experience_years",   # стаж, лет (NaN, если не работает) <- -DAYS_EMPLOYED / 365.25
    "not_working_flag",   # 1 = пенсионер/безработный (аналог DAYS_EMPLOYED_ANOM из EDA)
    "children_count",     # число детей              <- CNT_CHILDREN
    "own_realty",         # есть недвижимость 0/1    <- FLAG_OWN_REALTY
    "own_car",            # есть авто 0/1            <- FLAG_OWN_CAR
    "income_type",        # тип занятости            <- NAME_INCOME_TYPE
    "education",          # образование              <- NAME_EDUCATION_TYPE
    "family_status",      # семейное положение       <- NAME_FAMILY_STATUS
]

# Колонки сырого датасета, которые нужны для обучения.
RAW_REQUIRED = [
    "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "DAYS_BIRTH", "DAYS_EMPLOYED",
    "CNT_CHILDREN", "FLAG_OWN_REALTY", "FLAG_OWN_CAR",
    "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE", "NAME_FAMILY_STATUS",
]

# Денежные колонки, для которых считаем границы клиппинга (выбросы: в датасете есть
# доход 117 млн при медиане ~150 тыс.).
CLIP_COLUMNS = ["annual_income", "credit_amount", "monthly_payment"]

# Итоговый набор признаков, который подаётся в модель (порядок важен и фиксирован).
MODEL_FEATURES = [
    # логарифмы вместо сырых сумм: сглаживают тяжёлый правый хвост (вывод №4 из EDA)
    "log_income", "log_credit", "log_payment",
    # отношения: обычно сильнее сырых сумм
    "credit_income_ratio", "annuity_income_ratio", "credit_term_months", "experience_to_age",
    # прямые ответы формы
    "age_years", "experience_years", "not_working_flag",
    "children_count", "own_realty", "own_car",
    # категории
    "income_type", "education", "family_status",
]
CATEGORICAL_FEATURES = ["income_type", "education", "family_status"]


# ----------------------------------------------------------------------------
# 2. ОБЩИЕ ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ----------------------------------------------------------------------------

def _as_category(series: pd.Series, allowed: list[str]) -> pd.Series:
    """Строка -> category с ФИКСИРОВАННЫМ списком значений.

    Значения вне списка (например, "Unknown") превращаются в NaN. Фиксированные категории
    гарантируют, что LightGBM/CatBoost закодируют их одинаково на обучении и в сервисе.
    """
    cleaned = series.where(series.isin(allowed))  # значения вне списка -> NaN явно
    return pd.Series(pd.Categorical(cleaned, categories=allowed), index=series.index)


# ----------------------------------------------------------------------------
# 3. СЫРОЙ ДАТАСЕТ -> КАНОНИЧЕСКАЯ ТАБЛИЦА (для обучения)
# ----------------------------------------------------------------------------

def raw_to_canonical(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series | None]:
    """Берёт application_train.csv и возвращает (каноническая таблица, TARGET).

    Из 122 колонок оставляем только те, что соответствуют полям формы. Всё остальное
    (EXT_SOURCE_*, блок про здание, FLAG_DOCUMENT_*, пол и т.д.) отбрасывается намеренно:
    пользователь эти данные в форме не введёт, значит и модель на них учиться не должна.
    """
    missing = [c for c in RAW_REQUIRED if c not in df_raw.columns]
    if missing:
        raise KeyError(f"В сыром датасете нет колонок: {missing}")

    out = pd.DataFrame(index=df_raw.index)

    # --- деньги: в датасете уже числа, только приводим к float ---
    out["annual_income"] = df_raw["AMT_INCOME_TOTAL"].astype(float)   # доход за ГОД
    out["credit_amount"] = df_raw["AMT_CREDIT"].astype(float)
    # AMT_ANNUITY = регулярный платёж по кредиту. Есть ~12 пропусков в train;
    # не удаляем строки, пропуск обработает модель (бустинги умеют работать с NaN).
    out["monthly_payment"] = df_raw["AMT_ANNUITY"].astype(float)

    # --- возраст: в датасете DAYS_BIRTH отрицательный (дни ДО подачи заявки) ---
    out["age_years"] = -df_raw["DAYS_BIRTH"] / DAYS_IN_YEAR

    # --- стаж: обрабатываем «ловушку» DAYS_EMPLOYED == 365243 (см. раздел 5 EDA) ---
    anomaly = df_raw["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY
    experience = -df_raw["DAYS_EMPLOYED"] / DAYS_IN_YEAR
    out["experience_years"] = experience.where(~anomaly)  # аномалия -> NaN, как в EDA
    out["not_working_flag"] = anomaly.astype(int)         # аналог DAYS_EMPLOYED_ANOM

    # --- простые признаки ---
    out["children_count"] = df_raw["CNT_CHILDREN"].astype(int)
    out["own_realty"] = (df_raw["FLAG_OWN_REALTY"] == "Y").astype(int)  # Y/N -> 1/0
    out["own_car"] = (df_raw["FLAG_OWN_CAR"] == "Y").astype(int)

    # --- категории ---
    out["income_type"] = _as_category(df_raw["NAME_INCOME_TYPE"], INCOME_TYPES)
    out["education"] = _as_category(df_raw["NAME_EDUCATION_TYPE"], EDUCATION_TYPES)
    out["family_status"] = _as_category(df_raw["NAME_FAMILY_STATUS"], FAMILY_STATUSES)

    y = df_raw["TARGET"].astype(int) if "TARGET" in df_raw.columns else None
    return out[CANON_COLUMNS], y


# ----------------------------------------------------------------------------
# 4. ФОРМА С САЙТА -> КАНОНИЧЕСКАЯ ТАБЛИЦА (для инференса)
# ----------------------------------------------------------------------------

def _get_number(payload: dict, key: str, label: str, lo: float, hi: float) -> float:
    """Достаёт число из формы и проверяет диапазон. Ошибки понятны пользователю."""
    if key not in payload or payload[key] in (None, ""):
        raise ValueError(f"Поле «{label}» обязательно")
    try:
        value = float(str(payload[key]).replace(",", ".").replace(" ", ""))
    except ValueError:
        raise ValueError(f"Поле «{label}» должно быть числом") from None
    if not (lo <= value <= hi):
        raise ValueError(f"Поле «{label}» должно быть в диапазоне от {lo:g} до {hi:g}")
    return value


def _get_flag(payload: dict, key: str, label: str) -> int:
    """Да/нет из формы -> 1/0. Принимает bool, 0/1, «Да»/«Нет», yes/no, Y/N."""
    if key not in payload or payload[key] is None:
        raise ValueError(f"Поле «{label}» обязательно")
    raw = str(payload[key]).strip().lower()
    if raw in {"1", "true", "да", "yes", "y"}:
        return 1
    if raw in {"0", "false", "нет", "no", "n"}:
        return 0
    raise ValueError(f"Поле «{label}»: ожидается «Да» или «Нет»")


def _get_choice(payload: dict, key: str, label: str,
                ru_map: dict[str, str], allowed: list[str]) -> str:
    """Выбор из списка. Принимает русскую подпись ИЛИ готовое значение датасета."""
    value = payload.get(key)
    if value is None or str(value).strip() == "":
        raise ValueError(f"Поле «{label}» обязательно")
    value = str(value).strip()
    value = ru_map.get(value, value)  # русская подпись -> значение датасета
    if value not in allowed:
        raise ValueError(f"Поле «{label}»: недопустимое значение «{payload[key]}»")
    return value


def form_to_canonical(payload: dict[str, Any]) -> pd.DataFrame:
    """Одна анкета с сайта (dict) -> каноническая таблица из одной строки.

    Ожидаемые ключи payload:
        annual_income      годовой доход
        credit_amount      сумма кредита
        monthly_payment    ежемесячный платёж (фронтенд может посчитать его калькулятором
                           из срока и ставки, чтобы пользователь не вводил его вручную)
        age_years          возраст, полных лет
        experience_years   стаж, лет (можно не передавать, если пенсионер/безработный)
        income_type, education, family_status   подписи из словарей *_RU выше
        children_count     число детей
        own_realty, own_car   да/нет

    При любой ошибке бросает ValueError с понятным текстом (его можно показать пользователю
    или вернуть из FastAPI как HTTP 422).
    """
    # Деньги (масштаб приводим к «единицам датасета», см. FORM_TO_DATASET_CURRENCY)
    income = _get_number(payload, "annual_income", "Годовой доход", 1, 1e9)
    credit = _get_number(payload, "credit_amount", "Сумма кредита", 1, 1e9)
    payment = _get_number(payload, "monthly_payment", "Ежемесячный платёж", 1, 1e9)
    k = FORM_TO_DATASET_CURRENCY

    age = _get_number(payload, "age_years", "Возраст", 18, 100)
    children = _get_number(payload, "children_count", "Количество детей", 0, 20)

    income_type = _get_choice(payload, "income_type", "Тип занятости",
                              INCOME_TYPE_RU, INCOME_TYPES)
    education = _get_choice(payload, "education", "Образование", EDUCATION_RU, EDUCATION_TYPES)
    family = _get_choice(payload, "family_status", "Семейное положение",
                         FAMILY_STATUS_RU, FAMILY_STATUSES)

    # Стаж. Повторяем логику обучения: у пенсионеров/безработных стаж = NaN + флаг = 1,
    # даже если пользователь что-то ввёл (в датасете у них стажа нет вообще).
    if income_type in NOT_WORKING_INCOME_TYPES:
        experience, not_working = np.nan, 1
    else:
        experience = _get_number(payload, "experience_years", "Стаж", 0, 80)
        if experience > age - 14:  # начать работать раньше ~14 лет нереалистично
            raise ValueError("Стаж не может быть больше, чем возраст минус 14 лет")
        not_working = 0

    row = {
        "annual_income": income * k,
        "credit_amount": credit * k,
        "monthly_payment": payment * k,
        "age_years": age,
        "experience_years": experience,
        "not_working_flag": not_working,
        "children_count": int(children),
        "own_realty": _get_flag(payload, "own_realty", "Своя недвижимость"),
        "own_car": _get_flag(payload, "own_car", "Свой автомобиль"),
        "income_type": income_type,
        "education": education,
        "family_status": family,
    }
    df = pd.DataFrame([row], columns=CANON_COLUMNS)

    # Категории — с тем же фиксированным списком, что и при обучении
    df["income_type"] = _as_category(df["income_type"], INCOME_TYPES)
    df["education"] = _as_category(df["education"], EDUCATION_TYPES)
    df["family_status"] = _as_category(df["family_status"], FAMILY_STATUSES)
    return df


# ----------------------------------------------------------------------------
# 5. ПРИЗНАКИ ДЛЯ МОДЕЛИ (общий код для обучения и сервиса)
# ----------------------------------------------------------------------------

def fit_clip_bounds(canon: pd.DataFrame, q_low: float = 0.001,
                    q_high: float = 0.999) -> dict[str, tuple[float, float]]:
    """Считает границы клиппинга по квантилям. ВЫЗЫВАТЬ ТОЛЬКО НА ОБУЧАЮЩЕЙ ВЫБОРКЕ.

    Границы считаются один раз на train и сохраняются вместе с моделью (это просто
    словарь чисел, его удобно положить в json). Если пересчитывать их на новых данных
    или на валидации, получится утечка информации, а в сервисе на одной анкете квантили
    вообще посчитать нельзя.
    """
    return {
        col: (float(canon[col].quantile(q_low)), float(canon[col].quantile(q_high)))
        for col in CLIP_COLUMNS
    }


def build_features(canon: pd.DataFrame,
                   clip_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Каноническая таблица -> матрица признаков X (колонки ровно MODEL_FEATURES)."""
    X = canon.copy()

    # 1) Клиппинг выбросов по границам, посчитанным на train.
    #    Делаем ДО ratio и логарифмов, чтобы один экстремальный доход не ломал отношения.
    for col, (lo, hi) in clip_bounds.items():
        X[col] = X[col].clip(lo, hi)

    # 2) Защита от деления на ноль: 0 -> NaN (модель умеет работать с пропусками).
    income = X["annual_income"].where(X["annual_income"] > 0)
    payment = X["monthly_payment"].where(X["monthly_payment"] > 0)

    # 3) Отношения. Обычно сильнее сырых сумм.
    X["credit_income_ratio"] = X["credit_amount"] / income          # кредит / годовой доход
    X["annuity_income_ratio"] = X["monthly_payment"] / income       # платёж / годовой доход
    X["credit_term_months"] = X["credit_amount"] / payment          # примерный срок, мес.
    X["experience_to_age"] = X["experience_years"] / X["age_years"]  # доля жизни «в стаже»

    # 4) Логарифмы. log1p безопасен для нуля. Деревьям монотонное преобразование не нужно,
    #    но логистической регрессии/нейросети с тяжёлыми хвостами оно очень помогает.
    X["log_income"] = np.log1p(X["annual_income"])
    X["log_credit"] = np.log1p(X["credit_amount"])
    X["log_payment"] = np.log1p(X["monthly_payment"])

    # 5) inf (на случай экзотических значений) -> NaN
    X = X.replace([np.inf, -np.inf], np.nan)

    # Возвращаем колонки строго в фиксированном порядке
    return X[MODEL_FEATURES]


# ----------------------------------------------------------------------------
# 6. ВЫСОКОУРОВНЕВЫЕ ФУНКЦИИ: ЭТО ТО, ЧТО ВЫЗЫВАЕТЕ СНАРУЖИ
# ----------------------------------------------------------------------------

def prepare_train(df_raw: pd.DataFrame
                  ) -> tuple[pd.DataFrame, pd.Series, dict[str, tuple[float, float]]]:
    """Сырой application_train -> (X, y, clip_bounds).

    ВАЖНО: если вы делаете train/valid split, правильнее вызвать raw_to_canonical() один раз,
    разбить каноническую таблицу, посчитать fit_clip_bounds() только на train-части и
    применить build_features() к обеим частям. Эта функция — быстрый вариант «всё сразу»
    для первого эксперимента.
    """
    canon, y = raw_to_canonical(df_raw)
    if y is None:
        raise KeyError("В сыром датасете нет колонки TARGET")
    clip_bounds = fit_clip_bounds(canon)
    return build_features(canon, clip_bounds), y, clip_bounds


def prepare_inference(payload: dict[str, Any],
                      clip_bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Анкета с сайта (dict) -> матрица признаков из одной строки для model.predict_proba()."""
    return build_features(form_to_canonical(payload), clip_bounds)


# ----------------------------------------------------------------------------
# 7. САМОПРОВЕРКА: python data_prep.py
# ----------------------------------------------------------------------------

if __name__ == "__main__":
    from pathlib import Path

    csv = Path("data/raw/application_train.csv")
    if csv.exists():
        df_raw = pd.read_csv(csv)
    else:
        # Мини-датасет в формате application_train, чтобы проверить код без данных
        df_raw = pd.DataFrame({
            "TARGET": [0, 1, 0],
            "AMT_INCOME_TOTAL": [180000.0, 90000.0, 117000000.0],
            "AMT_CREDIT": [500000.0, 250000.0, 900000.0],
            "AMT_ANNUITY": [25000.0, 12000.0, np.nan],
            "DAYS_BIRTH": [-12775, -9125, -23360],           # 35, 25, 64 года
            "DAYS_EMPLOYED": [-1826, -365, DAYS_EMPLOYED_ANOMALY],
            "CNT_CHILDREN": [1, 0, 0],
            "FLAG_OWN_REALTY": ["Y", "N", "Y"],
            "FLAG_OWN_CAR": ["N", "N", "Y"],
            "NAME_INCOME_TYPE": ["Working", "Student", "Pensioner"],
            "NAME_EDUCATION_TYPE": ["Higher education", "Incomplete higher",
                                    "Secondary / secondary special"],
            "NAME_FAMILY_STATUS": ["Married", "Single / not married", "Unknown"],
        })

    X, y, bounds = prepare_train(df_raw)
    print("X:", X.shape, "| дефолтов:", y.mean().round(3))
    print("clip_bounds:", {k: tuple(round(v) for v in b) for k, b in bounds.items()})

    # Проверка согласованности: та же анкета через форму должна дать те же признаки
    form = {
        "annual_income": 180000, "credit_amount": 500000, "monthly_payment": 25000,
        "age_years": 35, "experience_years": 5,
        "income_type": "Наёмный сотрудник", "education": "Высшее",
        "family_status": "Женат / замужем", "children_count": 1,
        "own_realty": "Да", "own_car": "Нет",
    }
    X_form = prepare_inference(form, bounds)
    print(X_form.T)
    # сравниваем с первой строкой обучающей выборки (возраст/стаж округлены в форме, поэтому atol)
    num = [c for c in MODEL_FEATURES if c not in CATEGORICAL_FEATURES]
    assert np.allclose(X_form[num].iloc[0], X[num].iloc[0], atol=0.05, equal_nan=True)
    print("OK: форма и сырой датасет дают одинаковые признаки")
