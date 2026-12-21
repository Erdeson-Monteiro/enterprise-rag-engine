.PHONY: install format lint typecheck test eval check run docker-up docker-down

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
	pytest --cov=app --cov-report=term-missing --cov-fail-under=85

eval:
	python -m eval.evaluate

check: lint typecheck test eval

run:
	uvicorn app.main:app --reload

docker-up:
	docker compose up -d --build

docker-down:
	docker compose down
