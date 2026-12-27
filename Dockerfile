FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STOCKLAB_HOST=0.0.0.0 \
    STOCKLAB_PORT=8018

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid appuser --shell /usr/sbin/nologin --create-home appuser && \
    mkdir -p /app/data && chown -R appuser:appuser /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Explicit runtime whitelist only (never COPY . . so local .env or data/ can never enter image layers)
COPY --chown=appuser:appuser app.py pyproject.toml ./
COPY --chown=appuser:appuser stocklab ./stocklab
COPY --chown=appuser:appuser web ./web
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser custom_strategies ./custom_strategies

USER appuser

EXPOSE 8018

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8018"]
