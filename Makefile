.PHONY: install format lint typecheck test test-integration eval eval-baseline check run docker-up docker-down

install:
	python -m pip install -e ".[dev]"

format:
	ruff format .

lint:
	ruff check .
	ruff format --check .

typecheck:
	mypy app

test:
	pytest -m "not integration" --cov=app --cov-report=term-missing --cov-fail-under=85

test-integration:
	pytest -m integration -v

eval:
	python -m eval.evaluate --provider fastembed

eval-baseline:
	python -m eval.evaluate --provider lexical_hash

check: lint typecheck test

run:
	uvicorn app.main:app --reload

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
