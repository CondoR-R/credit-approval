# ML service container: only inference dependencies + model artifacts.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# System deps kept minimal (sklearn wheels usually don't need compilers).
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
  && rm -rf /var/lib/apt/lists/*

COPY ml_service/requirements.txt /app/requirements.txt
RUN pip install --upgrade pip && pip install -r /app/requirements.txt

# Only what ML service needs: code + data prep + model artifacts.
COPY ml_service /app/ml_service
COPY utils /app/utils
COPY model /app/model

EXPOSE 8002

CMD ["uvicorn", "ml_service.app.main:app", "--host", "0.0.0.0", "--port", "8002"]
