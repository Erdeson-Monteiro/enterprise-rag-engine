# Enterprise RAG Engine

> **Implementação de referência orientada a produção para Retrieval-Augmented Generation (RAG) com busca híbrida nativa no Qdrant, Cross-Encoder multilíngue e cache vetorial no Redis Stack.**

[![CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Dense%20%2B%20Sparse%20RRF-DC244C)](https://qdrant.tech/)
[![Redis Stack](https://img.shields.io/badge/Redis%20Stack-HNSW%20KNN-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## O que está implementado de ponta a ponta

- **Embeddings neurais multilíngues + Sparse BM25 reais (ONNX local via FastEmbed, sem exigir API key):**
  - Denso: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 dimensões, PT-BR nativo).
  - Esparso: `Qdrant/bm25` com stemmer em português para cálculo de IDF no servidor.
  - Suporte nativo via HTTP para **OpenAI** (e gateways compatíveis) e **Ollama**; `LexicalHashBaseline` existe explicitamente apenas como baseline léxico determinístico para testes unitários rápidos.
- **Busca híbrida 100% no servidor Qdrant (multi-worker / multi-réplica safe):**
  - Coleção com vetores nomeados `dense` (`COSINE`) e `sparse` (`Modifier.IDF`).
  - Fusão **Reciprocal Rank Fusion (RRF)** nativa no Qdrant (`Prefetch` + `FusionQuery`) ou fusão ponderada via `query_batch_points` em um único RPC — **zero BM25 em RAM**, **zero `scroll` na inicialização** e **zero locks em chamadas de rede**.
- **Reranking neural Cross-Encoder:** `BAAI/bge-reranker-v2-m3-int8` (multilíngue INT8) calibrado com sigmoide atrás do `Reranker` Protocol, com explainability por componente (`vector`, `lexical`, `fused`, `rerank`).
- **Cache semântico `O(log N)` no Redis Stack (RediSearch HNSW):**
  - Índice `FT.CREATE ... VECTOR HNSW` consultado em **um único round-trip `FT.SEARCH KNN 1`** com pré-filtragem por `TAG` (`filter_sig`, `cache_kind`) e TTL nativo — sem varredura `SCAN/GET`.
  - Cacheia tanto resultados de `/search` quanto **respostas completas geradas em `/ask`** (pulando a chamada à LLM com `llm_called=false` em hits semânticos).
- **Ingestão real e ciclo de vida atômico de chunks:**
  - Upload de arquivos **PDF, Markdown (`.md`) e TXT** em `POST /documents/upload` com chunking sentence-aware e overlap.
  - Reindexar um documento limpa automaticamente os chunks antigos daquele `parent_id` antes de gravar os novos; `DELETE /documents/{id}` remove o documento único ou todos os chunks derivados de forma atômica.
- **Geração RAG síncrona e streaming SSE:** `POST /ask` e `POST /ask/stream` (`text/event-stream` com eventos `sources`, `token` e `done`) com citações inline `[1]`, `[2]`, suporte a OpenAI, Ollama e fallback extrativo determinístico.
- **Segurança e observabilidade:** inicialização limpa via `lifespan` do FastAPI, autenticação opcional `X-API-Key` (`hmac.compare_digest`), **rate limiting distribuído via Redis ZSET** com suporte a `X-Forwarded-For` (`TRUST_PROXY_HEADERS`), sanitização de `X-Request-ID`, logs estruturados em JSON e **histogramas Prometheus reais** (`_bucket`, `_sum`, `_count`) em `/metrics`.

---

## Arquitetura

```mermaid
flowchart LR
    Client["Client"] --> API["FastAPI (lifespan)\nAuth · Redis Rate Limit · JSON Logs · /metrics"]
    API -->|POST /documents & /upload| Parser["PDF/MD/TXT Parser + Chunker\nAtomic delete_by_parent"]
    Parser --> Models["FastEmbed ONNX\nDense PT-BR + Sparse BM25"]
    Models --> Qdrant["Qdrant\nNamed Dense + Sparse (Modifier.IDF)\nServer-side Prefetch + RRF"]

    API -->|POST /search & /ask| Cache["Redis Stack (RediSearch HNSW)\nSingle O(log N) FT.SEARCH KNN 1\nSearch + Answer Cache"]
    Cache -->|Hit| Fast["Resposta imediata\ncache_hit=true · llm_called=false"]
    Cache -->|Miss| Qdrant
    Qdrant --> Rerank["Cross-Encoder\nBAAI/bge-reranker-v2-m3-int8"]
    Rerank -->|/search| SearchOut["SearchResponse + ScoreBreakdown"]
    Rerank -->|/ask & /ask/stream| LLM["LLM Provider\n(OpenAI | Ollama | Extractive)"]
    LLM --> AskOut["Grounded Answer / SSE + Citations"]
```

Consulte [docs/architecture.md](docs/architecture.md) para os diagramas completos, contratos `Protocol` e ADRs (incluindo trade-offs conhecidos).

---

## Benchmark real de relevância (`eval/`)

Medido com modelos ONNX reais (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, `Qdrant/bm25` português e `BAAI/bge-reranker-v2-m3-int8`) sobre o corpus em [eval/dataset.json](eval/dataset.json): **50 documentos corporativos em PT-BR** com clusters de distratores próximos e **48 consultas** divididas em 3 categorias:
- `exact_technical` (16): códigos de erro (`ERR-5048`, `ERR-3019`), CVEs (`CVE-2025-8841`), requisitos PCI-DSS e siglas exatas.
- `hard_negative` (16): políticas muito próximas que exigem desambiguação (ex.: férias CLT vs estágio vs PJ vs plantão TI; viagem nacional vs internacional).
- `semantic_paraphrase` (16): paráfrases semânticas em português com mínima ou nenhuma sobreposição de palavras-chave.

| Modo | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | R@1 (`exact_technical`) | R@1 (`hard_negative`) | R@1 (`semantic_paraphrase`) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BM25-only (Sparse) | 0.750 | 0.854 | 0.875 | 0.799 | 0.818 | 1.000 | 0.938 | 0.312 | 5.45 | 6.60 |
| Dense-only (Vector) | 0.812 | 0.938 | 0.958 | 0.872 | 0.894 | 0.875 | 0.812 | 0.750 | 4.68 | 5.52 |
| Hybrid (Weighted) | 0.833 | 0.917 | 0.979 | 0.882 | 0.906 | 1.000 | 0.938 | 0.562 | 4.75 | 5.48 |
| Hybrid (RRF) | 0.833 | 0.875 | 0.938 | 0.866 | 0.884 | 1.000 | 0.875 | 0.625 | 4.84 | 5.48 |
| **Hybrid (RRF) + Cross-Encoder** | **0.958** | **0.958** | **0.958** | **0.958** | **0.958** | **1.000** | **1.000** | **0.875** | 1225.04 | 1385.49 |

**Leitura dos trade-offs reais:**
- `BM25-only` acerta `1.000` em códigos técnicos, mas cai para `0.312` em paráfrases PT-BR.
- `Dense-only` sobe paráfrases para `0.750`, mas perde precisão em códigos exatos (`0.875`) e distratores próximos (`0.812`).
- `Hybrid (RRF)` combina ambos em ~5 ms, e o **Cross-Encoder** eleva o Recall@1 global para **`0.958`** (`+20,8 pp` sobre BM25 e `+14,6 pp` sobre Dense) ao custo de ~1,2 s em CPU — justamente onde o cache semântico HNSW no Redis Stack elimina essa latência em consultas equivalentes.

Para reproduzir localmente:

```bash
make eval
```

---

## Como executar

### Stack completo com Docker Compose (FastAPI + Qdrant + Redis Stack + FastEmbed)

```bash
git clone https://github.com/Erdeson-Monteiro/enterprise-rag-engine.git
cd enterprise-rag-engine

docker compose up -d --build
docker compose ps
```

> Na primeira subida, o container baixa os modelos ONNX para o volume persistente `fastembed_cache`. Reinícios seguintes sobem em poucos segundos.

- Documentação interativa (Swagger): <http://localhost:8000/docs>
- Health check de dependências: <http://localhost:8000/health>
- Métricas Prometheus: <http://localhost:8000/metrics>

### Execução local (Python 3.11+)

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
| `GET` | `/health` | Status da aplicação, modelos ativos e saúde de Qdrant / Redis Stack |
| `GET` | `/metrics` | Métricas Prometheus com histogramas de latência e hits/misses por tipo |
| `POST` | `/documents` | Indexa/atualiza documentos JSON (com `chunk: true` e substituição atômica) |
| `POST` | `/documents/upload` | Upload de `.pdf`, `.md` ou `.txt` com extração de texto e chunking |
| `GET` | `/documents/{id}` | Inspeciona um documento ou chunk (`doc:chunk-0`) |
| `DELETE` | `/documents/{id}` | Apaga um chunk específico ou todos os chunks de um `parent_id` |
| `POST` | `/search` | Busca `hybrid`, `dense` ou `sparse` com filtros, Cross-Encoder e cache HNSW |
| `POST` | `/ask` | RAG completo com citações e cache semântico de resposta (`llm_called`) |
| `POST` | `/ask/stream` | Streaming SSE (`sources`, `token`, `done`) |
| `DELETE` | `/cache` | Limpa o índice de cache semântico |

### Exemplos (`curl`)

#### Upload de arquivo PDF ou Markdown

```bash
curl -X POST http://localhost:8000/documents/upload \
  -F 'file=@politica.pdf' \
  -F 'document_id=politica-seguranca' \
  -F 'metadata_json={"department":"security"}' \
  -F 'chunk=true'
```

#### Busca híbrida com filtros de metadados

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "como solicitar dias de descanso remunerado",
    "mode": "hybrid",
    "top_k": 5,
    "filters": {"department": "hr"},
    "use_reranker": true
  }'
```

#### Pergunta RAG com citações e streaming SSE

```bash
# Síncrono (com cache de resposta em Redis Stack)
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"Qual é a política de autenticação na VPN?","top_k":3}'

# Streaming SSE
curl -N -X POST http://localhost:8000/ask/stream \
  -H 'Content-Type: application/json' \
  -d '{"query":"Qual é a política de autenticação na VPN?","top_k":3}'
```

---

## Testes, qualidade e CI

```bash
make check             # ruff check + ruff format --check + mypy + testes unitários (>=85% cov)
make test-integration  # testes reais contra Qdrant v1.15.5 + Redis Stack 7.4
make eval              # benchmark PT-BR com modelos ONNX reais
```

O pipeline em [.github/workflows/ci.yml](.github/workflows/ci.yml) executa três jobs independentes:
1. **`quality`:** `ruff check`, `ruff format --check`, `mypy app` e `pytest -m "not integration"` com cobertura mínima de **85%** (**90%+ atual**).
2. **`integration`:** sobe containers reais de **`qdrant/qdrant:v1.15.5`** e **`redis/redis-stack-server:7.4.0-v3`** e valida busca híbrida nativa, ciclo atômico de chunks, cache HNSW RediSearch, cache de resposta no `/ask` e rate limit distribuído.
3. **`docker-build`:** valida o build da imagem Docker não-root de produção.

---

## Configuração por ambiente

Todas as variáveis estão em [.env.example](.env.example). Principais opções:

| Variável | Padrão | Descrição |
|---|---:|---|
| `VECTOR_STORE_BACKEND` | `memory` | `memory` ou `qdrant` (`qdrant` no Docker Compose) |
| `CACHE_BACKEND` | `memory` | `memory` ou `redis` (RediSearch HNSW no Docker Compose) |
| `RATE_LIMIT_BACKEND` | `memory` | `memory` ou `redis` (ZSET distribuído no Docker Compose) |
| `EMBEDDING_PROVIDER` | `fastembed` | `fastembed`, `openai`, `ollama` ou `lexical_hash` (testes) |
| `SPARSE_PROVIDER` | `fastembed_bm25` | `fastembed_bm25` (`Qdrant/bm25`) ou `lexical_tf` (testes) |
| `RERANKER_PROVIDER` | `fastembed` | `fastembed` (`BAAI/bge-reranker-v2-m3-int8`), `lexical` ou `none` |
| `LLM_PROVIDER` | `extractive` | `extractive`, `openai` ou `ollama` |
| `FUSION_STRATEGY` | `rrf` | `rrf` (nativo no Qdrant) ou `weighted` |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | Similaridade cosseno mínima para cache hit |
| `TRUST_PROXY_HEADERS` | `false` | Lê IP real de `X-Forwarded-For` atrás de reverse proxy |
| `API_KEY` | vazio | Quando definido, exige cabeçalho `X-API-Key` |

---

## Estrutura do projeto

```text
app/
├── cache.py          # RediSearch HNSW O(log N) + InMemory LRU/TTL (search + ask)
├── config.py         # Configurações tipadas via Pydantic Settings
├── embeddings.py     # FastEmbed ONNX (Dense PT-BR + Sparse BM25), OpenAI, Ollama, baseline
├── generation.py     # RAGPipeline (answer cache + SSE stream) e LLMProviders
├── ingestion.py      # Extração de texto para uploads PDF, Markdown e TXT
├── main.py           # FastAPI factory com lifespan, middlewares e rotas REST/SSE
├── observability.py  # Logs estruturados em JSON e histogramas Prometheus
├── reranker.py       # FastEmbed Cross-Encoder (BAAI/bge-reranker-v2-m3-int8) e lexical
├── retrieval.py      # HybridSearchEngine lock-free com ciclo atômico de chunks
├── schemas.py        # Contratos Pydantic v2 com validação estrita e exemplos OpenAPI
├── security.py       # X-API-Key, Redis/InMemory RateLimiter, X-Forwarded-For, Request-ID
├── stores.py         # QdrantVectorStore (Dense+Sparse RRF nativo) e InMemoryVectorStore
└── text.py           # Normalização multilíngue, tokenização e chunker sentence-aware
docs/
└── architecture.md   # Diagramas detalhados, fronteiras Protocol e ADRs
eval/
├── dataset.json      # 50 docs PT-BR + 48 queries (exact, hard_negative, semantic_paraphrase)
└── evaluate.py       # Benchmark Recall@1/3/5, MRR@5, NDCG@5 e latência por categoria
tests/
├── conftest.py       # Fixtures isoladas com lifespan
├── test_api.py       # API REST, upload PDF/MD, ciclo de chunks, SSE, proxy rate limit
├── test_cache.py     # Tie-breaking, TTL, LRU, RediSearch FT.SEARCH KNN e Redis rate limit
├── test_generation.py# Extractive, OpenAI/Ollama sync+stream e skip de LLM no answer cache
├── test_integration.py # Testes reais contra Qdrant v1.15.5 + Redis Stack 7.4 + FastEmbed
├── test_retrieval.py # Normalização, chunking, wrappers FastEmbed, fusão e benchmark
└── test_stores.py    # Qdrant named dense+sparse RRF, batch weighted e delete por parent_id
```

---

## Contribuição, segurança e licença

- Contribuições: [CONTRIBUTING.md](CONTRIBUTING.md)
- Segurança: [SECURITY.md](SECURITY.md)
- Licença: [MIT](LICENSE)
