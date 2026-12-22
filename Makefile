.DEFAULT_GOAL := help
.PHONY: help install format lint typecheck test check test-integration eval audit run seed docker-up docker-down

help: ## Lista os comandos
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "%-18s %s\n", $$1, $$2}'

install: ## Instala as dependências exatas do uv.lock
	uv sync --locked

format: ## Formata o código
	uv run ruff check --fix .
	uv run ruff format .

lint: ## Verifica estilo e problemas comuns
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## Verifica os tipos
	uv run mypy

test: ## Testes unitários com cobertura, sem rede
	uv run pytest -m "not integration" --cov

check: lint typecheck test ## Tudo que o CI exige e que roda sem rede

test-integration: ## Testes contra Qdrant e Redis Stack reais
	uv run pytest -m integration

eval: ## Benchmark com os modelos reais (leva alguns minutos)
	uv run python -m eval.evaluate

audit: ## Procura vulnerabilidades conhecidas nas dependências
	uv audit --locked --preview-features audit-command \
		--ignore-until-fixed GHSA-rr9w-vmjp-9cg9 # Pillow ImageMath: não processamos imagens.

run: ## Sobe a API local com recarga automática
	uv run uvicorn app.main:app --reload

seed: ## Indexa os documentos de exemplo na API que está rodando
	uv run python scripts/seed.py

docker-up: ## Sobe API, Qdrant e Redis Stack
	docker compose up --build --detach --wait

docker-down: ## Derruba os containers e mantém os dados
	docker compose down
