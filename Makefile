.PHONY: install format lint test check run

install:
	python -m pip install -e ".[dev]"

format:
	ruff format .

lint:
	ruff check .

test:
	pytest -q

check: lint test

run:
	uvicorn app.main:app --reload
