# Enterprise RAG Engine

Engine de RAG com busca híbrida (vetorial + BM25) e cache semântico, organizado para
execução local, containerização e evolução para backends persistentes.

![CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)

## O que existe hoje

- API tipada com FastAPI e Pydantic v2.
- Busca híbrida determinística: similaridade vetorial + BM25, com tokenização
  normalizada para português.
- Cache semântico thread-safe, invalidado após ingestão.
- Health check, request ID, logging de latência e documentação OpenAPI.
- Imagem Docker não-root e CI com lint e testes.
- Armazenamento em memória por padrão: ideal para desenvolvimento e demonstração.

Qdrant e Redis estão previstos na arquitetura original e permanecem no Compose para a
próxima camada de persistência. O fluxo atual não apresenta falsamente esses serviços
como fontes de dados ativas.

## Desenvolvimento local

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
uvicorn app.main:app --reload
```

A API fica em `http://localhost:8000/docs`. O modo local usa embeddings determinísticos e armazenamento em memória, permitindo validar a API sem iniciar dependências externas.

Validação completa:

```bash
make check
```

## Docker

```bash
cp .env.example .env
docker compose up -d --build
```

Ver logs:

```bash
docker compose logs -f api
```

## Endpoints

- `GET /health`: health check.
- `POST /documents`: indexa documentos.
- `POST /search`: executa busca híbrida e informa `cache_hit`.

Exemplo:

```bash
curl -X POST http://localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{"documents":[{"id":"policy-1","text":"Política de segurança corporativa","metadata":{"source":"hr"}}]}'

curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"seguranca corporativa","top_k":5}'
```

Consulte [enterprise_rag_engine.md](enterprise_rag_engine.md) para a visão de arquitetura,
[CONTRIBUTING.md](CONTRIBUTING.md) para o fluxo de contribuição e [SECURITY.md](SECURITY.md)
para reportar vulnerabilidades.
