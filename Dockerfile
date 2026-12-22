# syntax=docker/dockerfile:1
FROM python:3.15-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM python:3.15-slim
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_DIR=/app/.cache/fastembed
WORKDIR /app
RUN useradd --uid 1000 --create-home appuser \
    && install --directory --owner=1000 --group=1000 /app/.cache/fastembed
COPY --from=build /app/.venv ./.venv
COPY app ./app
USER 1000
EXPOSE 8000

# The first start downloads the ONNX models (about 800 MB), hence the long start period.
HEALTHCHECK --interval=15s --timeout=5s --start-period=10m --start-interval=3s --retries=4 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
