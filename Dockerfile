FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_DIR=/app/.cache/fastembed

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app
COPY eval ./eval
RUN pip install --no-cache-dir .

RUN adduser --disabled-password --gecos "" appuser \
    && mkdir -p /app/.cache/fastembed \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
