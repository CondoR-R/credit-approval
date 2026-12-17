# Credit Approval Service

Сервис предсказания одобрения кредита по данным анкеты пользователя.
Модель обучается на датасете **Home Credit Default Risk** (`data/raw/application_train.csv`).

Проект включает:
- подготовку данных (`utils/data_prep.py`);
- обучение/подбор модели (`model_training.ipynb`);
- подбор порога решения (`notebooks/threshold_selection.ipynb`);
- FastAPI backend;
- отдельный ML-сервис инференса;
- статический frontend (HTML/CSS/JS);
- Docker-контейнеризацию (3 контейнера) и оркестрацию через Docker Compose.

## Структура проекта

```text
.
├── backend/                  # Backend API (FastAPI, без ML-зависимостей)
│   ├── app/
│   │   ├── main.py           # HTTP API (/predict, /health)
│   │   ├── ml.py             # HTTP-клиент к ML-сервису
│   │   ├── ml_local.py       # Локальный fallback (без Docker)
│   │   └── schemas.py
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/                 # Frontend (static HTML/CSS/JS + nginx)
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   ├── nginx.conf            # Раздаёт статику и проксирует /predict в backend
│   └── Dockerfile
├── ml_service/               # ML inference service (FastAPI + sklearn/pandas)
│   ├── app/
│   │   ├── main.py           # /predict, /health
│   │   ├── ml.py             # Загрузка модели и инференс
│   │   └── schemas.py
│   ├── Dockerfile
│   └── requirements.txt
├── model/                    # Артефакты модели
│   ├── credit_default_model.pkl
│   └── decision_threshold.json
├── utils/
│   └── data_prep.py          # Единая подготовка данных (train + inference)
├── data/
│   └── raw/                  # Исходные CSV датасета Home Credit
├── notebooks/
│   └── threshold_selection.ipynb
├── 01_EDA.ipynb
├── model_training.ipynb
├── docker-compose.yml
├── .dockerignore
└── requirements.txt          # Локальные зависимости для ноутбуков/разработки
```

## Контейнеризация (3 контейнера)

В `docker-compose.yml` поднимаются 3 сервиса:

1. **`frontend`** (`frontend/Dockerfile`, `nginx:alpine`)
   - Содержит только статические файлы: `index.html`, `styles.css`, `app.js`, `nginx.conf`.
   - Nginx отдаёт фронтенд и проксирует API-запросы (`/predict`, `/health`, `/docs`) в `backend`.
   - Порт на хосте: `8080`.

2. **`backend`** (`backend/Dockerfile`, `python:3.12-slim`)
   - Содержит только API-слой (`backend/app`) и веб-зависимости (`fastapi`, `uvicorn`, `pydantic`, `httpx`).
   - **Не содержит** sklearn/pandas/joblib и не загружает модель напрямую.
   - Принимает запросы фронта и вызывает ML-сервис по HTTP (`ML_SERVICE_URL=http://ml-service:8002`).
   - Порт на хосте: `8000`.

3. **`ml-service`** (`ml_service/Dockerfile`, `python:3.12-slim`)
   - Содержит ML-код (`ml_service/app`), `utils/data_prep.py` и артефакты `model/`.
   - Устанавливает ML-зависимости: `pandas`, `numpy`, `scikit-learn`, `joblib` (+ FastAPI/uvicorn для HTTP API).
   - Загружает `model/credit_default_model.pkl` и `model/decision_threshold.json`, выполняет инференс.
   - Внешний порт не публикуется (доступен только внутри docker-сети по `ml-service:8002`).

### Что и почему лежит в каждом контейнере

- **frontend**: только статика и nginx-конфиг → минимальный образ, нет Python/ML.
- **backend**: только HTTP API и проксирование в ML-сервис → нет тяжёлых ML-библиотек.
- **ml-service**: только inference-стек и модель → ML-зависимости изолированы от API.

Это разделение упрощает независимое обновление фронта/бэкенда/модели и уменьшает лишние зависимости в контейнерах.

## Запуск в Docker (рекомендуется)

### Требования
- Docker Desktop / Docker Engine
- Docker Compose v2 (`docker compose ...`)

### 1. Подготовить артефакты модели

Перед сборкой контейнеров должны существовать файлы:
- `model/credit_default_model.pkl`
- `model/decision_threshold.json`

Если их нет — обучите модель локально (см. раздел ниже) или выполните ноутбук `model_training.ipynb`.

### 2. Собрать и запустить

Из корня проекта:

```bash
docker compose up --build
```

Или в фоне:

```bash
docker compose up --build -d
```

### 3. Проверить работу

- Frontend (UI): http://localhost:8080
- Backend health: http://localhost:8000/health
- Backend docs (Swagger): http://localhost:8000/docs
- ML service доступен внутри compose-сети как `http://ml-service:8002` (наружу не проброшен)

Пример запроса в backend:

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

### 4. Остановка

```bash
docker compose down
```

С удалением собранных образов (опционально):

```bash
docker compose down --rmi local
```

## Локальный запуск без Docker

### 1. Окружение

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> Для ноутбуков/обучения достаточно локального venv. Для контейнеров зависимости разделены по сервисам (`backend/requirements.txt`, `ml_service/requirements.txt`).

### 2. Обучение модели (если нужно пересобрать pkl)

Откройте и выполните `model_training.ipynb`, либо запустите:

```bash
source venv/bin/activate
jupyter nbconvert --to notebook --execute model_training.ipynb \
  --output model_training_executed.ipynb --ExecutePreprocessor.timeout=1800
```

В результате модель сохранится в `model/credit_default_model.pkl`.

### 3. Запуск сервисов локально (вариант с разделением backend + ML)

Терминал 1 (ML service):

```bash
source venv/bin/activate
PYTHONPATH=. uvicorn ml_service.app.main:app --host 127.0.0.1 --port 8002 --reload
```

Терминал 2 (Backend API):

```bash
source venv/bin/activate
ML_SERVICE_URL=http://127.0.0.1:8002 PYTHONPATH=. uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

Терминал 3 (Frontend static):

```bash
cd frontend
python3 -m http.server 5500
```

Открыть: http://127.0.0.1:5500

> В `frontend/app.js` настроено автоопределение: для локального статик-сервера на порту `5500` используется `http://localhost:8001/predict` по умолчанию для старого локального сценария; при запуске через Docker/nginx используется относительный `/predict` (same-origin). При необходимости задайте `window.CREDIT_CHECK_API_URL` перед `app.js`.

## API

### Backend (`backend`)

- `GET /health` — статус backend и доступности ML-сервиса
- `POST /predict` — предсказание по анкете

### ML service (`ml-service`)

- `GET /health` — статус загрузки модели
- `POST /predict` — инференс (внутренний endpoint, используется backend)

## Данные и модель

- Обучение использует только 11 полей анкеты, доступных пользователю в форме.
- Подготовка данных унифицирована в `utils/data_prep.py` (одинаковая логика для train и inference).
- В артефакте модели сохраняются `clip_bounds`, чтобы инференс повторял обучение.
- Порог решения хранится в `model/decision_threshold.json`.

## Примечания

- Если запускаете backend не из корня проекта, задавайте `PYTHONPATH=.`.
- Если порт занят, меняйте маппинг портов в `docker-compose.yml` (например `8081:80`, `8010:8000`).
- Модельная часть в Docker изолирована в `ml-service`; backend не тянет sklearn/pandas.
