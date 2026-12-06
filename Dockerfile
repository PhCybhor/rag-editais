FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt requirements-ml.txt ./
# ragas fica de fora: só a avaliação no host precisa dele.
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir "$(grep '^fastembed' requirements-ml.txt)"

COPY app ./app
COPY data ./data
COPY sql ./sql
COPY docker-entrypoint.sh /entrypoint.sh
RUN sed -i 's/\r$//' /entrypoint.sh && chmod +x /entrypoint.sh

ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/cache \
    HF_HOME=/cache/hf

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
