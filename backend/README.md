# Backend (FastAPI)

## Запуск

Из корня проекта:

```bash
source venv/bin/activate
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Сервис загрузит модель из `model/credit_default_model.pkl` и порог из `model/decision_threshold.json`.

## Эндпоинты

- `GET /health` — статус сервиса/модели.
- `POST /predict` — предсказание по анкете.

## Пример запроса

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "annual_income": 180000,
    "credit_amount": 500000,
    "monthly_payment": 25000,
    "age_years": 35,
    "experience_years": 5,
    "income_type": "Наёмный сотрудник",
    "education": "Высшее",
    "family_status": "Женат / замужем",
    "children_count": 1,
    "own_realty": "Да",
    "own_car": "Нет"
  }'
```

## Ошибки

- `422` — ошибка схемы/типов (Pydantic).
- `400` — бизнес-валидация данных анкеты (`data_prep`).
- `503` — модель/артефакты не загружены.
- `500` — внутренняя ошибка инференса.
