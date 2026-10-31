# Enterprise RAG Engine

Engine de RAG com busca híbrida (vetorial + BM25) e cache semântico.

## Desenvolvimento local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload
```

A API fica em `http://localhost:8000/docs`. O modo local usa embeddings determinísticos e armazenamento em memória, permitindo validar a API sem iniciar dependências externas.

## Docker

```bash
cp .env.example .env
docker compose up -d --build
```

## Endpoints

- `GET /health`: health check.
- `POST /documents`: indexa documentos.
- `POST /search`: executa busca híbrida e informa `cache_hit`.

Consulte [enterprise_rag_engine.md](enterprise_rag_engine.md) para a visão de arquitetura e padrões de commits.
