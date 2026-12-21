# Enterprise RAG Engine

> **Production-grade hybrid retrieval, reranking, semantic caching, and grounded RAG infrastructure.**

Uma engine completa de **Retrieval-Augmented Generation (RAG)** construída para ambientes
corporativos com foco em **precisão de recuperação**, **baixa latência**, **observabilidade**,
**segurança** e **testabilidade ponta a ponta**.

[![CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C)](https://qdrant.tech/)
[![Redis](https://img.shields.io/badge/Redis-Semantic%20Cache-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Principais capacidades

- **Busca híbrida configurável:** combina similaridade vetorial cosseno com ranking lexical **BM25**, com fusão **Weighted** ou **Reciprocal Rank Fusion (RRF)** e breakdown explicável de scores (`vector`, `lexical`, `fused`, `rerank`).
- **Reranking de precisão:** `LexicalCrossReranker` determinístico por cobertura, bigramas, frase exata e proximidade de termos — atrás de um `Protocol` pronto para plugar Cross-Encoders neurais.
- **Chunking inteligente + filtros de metadados:** segmentação sentence-aware com overlap configurável (`chunk: true`) e filtragem exata por metadados aplicada de forma consistente tanto no vetor quanto no BM25.
- **Cache semântico escopado:** suporte real a **Redis** (com TTL e namespace) e **InMemory** (LRU + TTL), isolado por filtros, imune a empates de score e com cache amplo (`top_k=100`) para atender consultas subsequentes maiores.
- **Pipeline RAG completo (`/ask`):** resposta fundamentada com **citações inline (`[1]`, `[2]`)**, provedor `extractive` zero-dependência para uso local/CI e integração HTTP pronta para **OpenAI** (e gateways compatíveis) ou **Ollama**.
- **Normalização multilíngue:** tokenização única (`NFKD` + remoção de acentos) compartilhada entre embeddings, BM25 e reranker — consultas sem acento em português funcionam com precisão total.
- **Segurança & Operação:** autenticação opcional por `X-API-Key` (comparação em tempo constante), rate limiting por janela deslizante (`429` + `Retry-After`), sanitização de `X-Request-ID`, logs estruturados em **JSON** e métricas **Prometheus** em `/metrics`.
- **Avaliação offline reproduzível:** benchmark automatizado (`eval/evaluate.py`) medindo **Recall@1/3/5**, **MRR@5**, **NDCG@5** e latência **p50/p95**.

---

## Arquitetura

```mermaid
flowchart LR
    Client["Client"] --> API["FastAPI\nAuth · Rate Limit · JSON Logs · /metrics"]
    API --> Cache["Semantic Cache\n(Memory LRU+TTL | Redis)"]
    Cache -->|Hit| Fast["Resposta rápida\ncache_hit=true"]
    Cache -->|Miss| Hybrid["Hybrid Search Engine"]
    Hybrid --> Vector["Vector Store\n(Memory | Qdrant)"]
    Hybrid --> Lexical["BM25 Lexical Index"]
    Vector --> Fusion["Weighted / RRF Fusion"]
    Lexical --> Fusion
    Fusion --> Rerank["Reranker"]
    Rerank -->|/search| Results["SearchResponse + ScoreBreakdown"]
    Rerank -->|/ask| LLM["LLM Provider\n(Extractive | OpenAI | Ollama)"]
    LLM --> Answer["AskResponse + Citations"]
```

Consulte [docs/architecture.md](docs/architecture.md) para os diagramas completos e **ADRs (Decisões Arquiteturais)**.

---

## Comece em menos de dois minutos

### Opção 1: Docker Compose completo (FastAPI + Qdrant + Redis)

Não é necessário configurar chaves de API para testar o stack completo de produção:

```bash
git clone https://github.com/Erdeson-Monteiro/enterprise-rag-engine.git
cd enterprise-rag-engine

docker compose up -d --build
docker compose ps
```

A API sobe conectada ao **Qdrant** (`VECTOR_STORE_BACKEND=qdrant`) e ao **Redis** (`CACHE_BACKEND=redis`) com healthchecks ativos nos três serviços.

- Swagger UI: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>
- Prometheus metrics: <http://localhost:8000/metrics>

Para encerrar:

```bash
docker compose down
```

### Opção 2: Execução local em memória (sem Docker)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

make run
```

---

## Endpoints da API

| Método | Rota | Descrição |
|---|---|---|
| `GET` | `/health` | Status da aplicação, backends ativos e saúde de Qdrant/Redis |
| `GET` | `/metrics` | Métricas em formato Prometheus (`text/plain; version=0.0.4`) |
| `POST` | `/documents` | Indexa/atualiza documentos (com `chunk: true` opcional) e invalida cache |
| `GET` | `/documents/{id}` | Consulta um documento ou chunk indexado |
| `DELETE` | `/documents/{id}` | Remove um documento do índice e invalida cache |
| `POST` | `/search` | Busca híbrida com filtros de metadados, reranking e cache semântico |
| `POST` | `/ask` | Pipeline RAG ponta a ponta retornando resposta fundamentada e citações |
| `DELETE` | `/cache` | Limpa manualmente o cache semântico |

### Exemplos rápidos (`curl`)

#### 1. Indexar documentos

```bash
curl -X POST http://localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "chunk": false,
    "documents": [
      {
        "id": "policy-mfa-1",
        "text": "A política de segurança corporativa exige autenticação multifator (MFA) na VPN e em repositórios críticos.",
        "metadata": {"source": "security", "department": "it"}
      }
    ]
  }'
```

#### 2. Busca híbrida com filtro de metadados e explainability

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "autenticacao multifator VPN",
    "top_k": 5,
    "filters": {"department": "it"},
    "use_reranker": true
  }'
```

#### 3. Pergunta RAG com citações fundamentadas (`/ask`)

```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "Qual é a exigência de autenticação para a VPN?",
    "top_k": 3
  }'
```

---

## Avaliação offline de relevância (`make eval`)

O módulo [eval/evaluate.py](eval/evaluate.py) executa um benchmark reproduzível sobre o corpus corporativo em [eval/dataset.json](eval/dataset.json) (consultas multilíngues e sem acentuação):

| Modo | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector-only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.206 | 1.518 |
| BM25-only | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.222 | 1.335 |
| Hybrid (Weighted) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.178 | 1.359 |
| Hybrid (RRF) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.210 | 1.382 |
| Hybrid (Weighted) + Reranker | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.781 | 2.991 |
| Hybrid (RRF) + Reranker | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 2.803 | 3.024 |

> Execute `make eval` a qualquer momento para reproduzir os números localmente.

---

## Qualidade, testes e CI

```bash
make check      # ruff check + ruff format --check + mypy + pytest (--cov >= 85%) + eval
make lint       # Ruff lint e verificação de formatação
make typecheck  # Checagem estática estrita com Mypy
make test       # Pytest com relatório de cobertura
make eval       # Benchmark de retrieval (Recall@K, MRR, NDCG, latência)
```

O pipeline em [.github/workflows/ci.yml](.github/workflows/ci.yml) valida automaticamente em todo push e pull request:
1. `ruff check .` e `ruff format --check .`
2. `mypy app`
3. `pytest --cov=app --cov-fail-under=85` (**93%+ de cobertura atual**)
4. `python -m eval.evaluate`
5. `docker build` da imagem de produção

---

## Configuração por ambiente

Todas as opções estão documentadas em [.env.example](.env.example). Principais variáveis:

| Variável | Padrão | Descrição |
|---|---:|---|
| `VECTOR_STORE_BACKEND` | `memory` | `memory` ou `qdrant` (`qdrant` no Docker Compose) |
| `CACHE_BACKEND` | `memory` | `memory` ou `redis` (`redis` no Docker Compose) |
| `EMBEDDING_PROVIDER` | `hash` | `hash`, `openai` ou `ollama` |
| `LLM_PROVIDER` | `extractive` | `extractive`, `openai` ou `ollama` |
| `FUSION_STRATEGY` | `weighted` | `weighted` ou `rrf` (Reciprocal Rank Fusion) |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | Similaridade cosseno mínima para cache hit |
| `SEMANTIC_CACHE_TTL_SECONDS` | `3600` | Tempo de vida (TTL) das entradas de cache |
| `API_KEY` | vazio | Quando definido, exige cabeçalho `X-API-Key` |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `120` | Limite de requisições por minuto por cliente |
| `OPENAI_API_KEY` | vazio | Chave para provedores `openai` (embeddings/LLM) |

---

## Estrutura do projeto

```text
app/
├── cache.py          # Cache semântico (InMemory LRU+TTL e Redis)
├── config.py         # Configurações tipadas via Pydantic Settings
├── embeddings.py     # Embedder Protocol (Hash, OpenAI, Ollama)
├── generation.py     # Pipeline RAG e LLMProvider (Extractive, OpenAI, Ollama)
├── main.py           # Factory FastAPI, middlewares e rotas REST
├── observability.py  # Logs estruturados em JSON e métricas Prometheus
├── reranker.py       # Reranker Protocol + LexicalCrossReranker
├── retrieval.py      # HybridSearchEngine (Vector + BM25 + Weighted/RRF + Chunking)
├── schemas.py        # Contratos Pydantic v2 com validação estrita e exemplos OpenAPI
├── security.py       # API Key auth, sliding-window rate limiter e Request-ID
├── stores.py         # VectorStore Protocol (InMemory e Qdrant)
└── text.py           # Normalização multilíngue, tokenização e chunker sentence-aware
docs/
└── architecture.md   # Diagramas detalhados e ADRs
eval/
├── dataset.json      # Corpus e queries anotadas para avaliação
└── evaluate.py       # Benchmark Recall@K, MRR@5, NDCG@5 e latência
tests/
├── conftest.py       # Fixtures isoladas por teste
├── test_api.py       # Testes ponta a ponta da API, auth, rate limit e métricas
├── test_cache.py     # Testes de empate, TTL, LRU, isolamento por filtro e Redis
├── test_generation.py# Testes de geração extrativa, OpenAI e Ollama (mock HTTP)
├── test_retrieval.py # Testes de normalização, chunking, BM25, RRF e benchmark
└── test_stores.py    # Testes de InMemoryVectorStore e QdrantVectorStore
```

---

## Contribuição e segurança

- Leia [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir um pull request.
- Para reportar vulnerabilidades de forma privada, siga [SECURITY.md](SECURITY.md).
- Nunca envie `.env`, chaves de API ou dados sensíveis para o repositório.

## Licença

Distribuído sob a licença [MIT](LICENSE).
