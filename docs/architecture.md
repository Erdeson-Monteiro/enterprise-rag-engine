# Arquitetura e Decisões Técnicas (ADRs)

Este documento detalha a arquitetura implementada no **Enterprise RAG Engine**, como cada componente escala fora de memória local e os trade-offs explícitos do desenho atual.

---

## Visão geral da arquitetura

```mermaid
flowchart TD
    Client["Client / App"] --> MW["FastAPI Middleware\n(Request-ID, Distributed Rate Limit, JSON Logs, Prometheus Histograms)"]
    MW --> Auth["Optional X-API-Key Auth\n(constant-time compare)"]
    Auth --> Routes{"REST / SSE API"}

    Routes -->|POST /documents & /documents/upload| Ingest["PDF / Markdown / TXT Parser\n+ Sentence-aware Chunker"]
    Ingest --> AtomicDel["Atomic delete_by_parent(parent_id)\n(prevents orphan chunks)"]
    AtomicDel --> DenseEmb["Dense Embedder\n(FastEmbed PT-BR ONNX | OpenAI | Ollama)"]
    AtomicDel --> SparseEmb["Sparse Embedder\n(Qdrant/bm25 Portuguese)"]
    DenseEmb --> Qdrant["Qdrant Vector Store\nNamed dense (COSINE) + sparse (Modifier.IDF)\nServer-side Prefetch + RRF"]
    SparseEmb --> Qdrant
    AtomicDel -->|invalidate| Cache

    Routes -->|POST /search| Cache["RediSearch HNSW Semantic Cache\nSingle O(log N) FT.SEARCH KNN 1\nTAG-scoped by (filter_sig, cache_kind)"]
    Cache -->|Hit| FastSearch["SearchResponse\n(cache_hit=true)"]
    Cache -->|Miss| Qdrant
    Qdrant --> Rerank["Cross-Encoder Reranker\n(BAAI/bge-reranker-v2-m3-int8)"]
    Rerank -->|store top-100| Cache
    Rerank --> SearchOut["SearchResponse + ScoreBreakdown"]

    Routes -->|POST /ask & /ask/stream| AskCache{"RediSearch Answer Cache\ncache_kind='ask'"}
    AskCache -->|Hit| FastAsk["AskResponse\n(cache_hit=true, llm_called=false)"]
    AskCache -->|Miss| Qdrant
    Rerank --> LLM["LLMProvider\n(Extractive | OpenAI | Ollama + SSE)"]
    LLM -->|store answer| AskCache
    LLM --> AskOut["AskResponse / SSE Stream + Citations"]
```

---

## Fronteiras e Injeção de Dependência

Todos os recursos externos e modelos ficam atrás de `Protocol` tipados e são inicializados no `lifespan` do FastAPI (sem I/O de rede no tempo de `import`):

| Camada | Protocol | Padrão de Execução (Docker / Local) | Baseline para Testes Unitários |
|---|---|---|---|
| Dense Embeddings | `Embedder` | `FastEmbedDenseEmbedding` (`paraphrase-multilingual-MiniLM-L12-v2`, 384d) ou `OpenAI` / `Ollama` | `LexicalHashBaseline` (léxico determinístico) |
| Sparse Embeddings | `SparseEmbedder` | `FastEmbedSparseEmbedding` (`Qdrant/bm25`, stemmer português) | `LexicalSparseBaseline` |
| Vector Store | `VectorStore` | `QdrantVectorStore` (Dense + Sparse + `Modifier.IDF` + `Prefetch/RRF` no servidor) | `InMemoryVectorStore` |
| Reranker | `Reranker` | `FastEmbedCrossEncoderReranker` (`BAAI/bge-reranker-v2-m3-int8`) | `LexicalCrossReranker` |
| Semantic Cache | `CacheBackend` | `RedisVectorCacheBackend` (RediSearch HNSW `FT.SEARCH KNN 1`) | `InMemoryCacheBackend` (LRU + TTL) |
| Rate Limiter | `RateLimiter` | `RedisRateLimiter` (Sorted Set sliding window) | `InMemoryRateLimiter` (com eviction) |
| Generation | `LLMProvider` | `OpenAILLMProvider` / `OllamaLLMProvider` / `ExtractiveLLMProvider` | `ExtractiveLLMProvider` |

---

## Decisões Arquiteturais (ADRs)

### ADR-01: Busca híbrida 100% no servidor Qdrant (zero BM25 em RAM)
Em arquiteturas multi-worker (`uvicorn --workers N`) ou multi-réplica (Kubernetes), manter `rank-bm25` na memória do processo Python causa divergência de índices entre réplicas e exige `scroll` completo do banco na inicialização. Por isso, o `QdrantVectorStore` armazena dois vetores nomeados por ponto:
- `dense`: embeddings neurais multilíngues com distância cosseno (HNSW);
- `sparse`: vetores esparsos `Qdrant/bm25` com `Modifier.IDF` calculado nativamente no servidor Qdrant.

A fusão RRF ocorre em uma única chamada RPC (`query_points` com `prefetch` + `FusionQuery(Fusion.RRF)`), e nenhuma trava (`RLock`) envolve chamadas de rede ou inferência de modelo.

### ADR-02: Cache semântico O(log N) com RediSearch HNSW + cache de resposta no `/ask`
Iterar chaves com `SCAN + GET` no Redis degrada linearmente (`O(N)` round-trips). O `RedisVectorCacheBackend` mantém um índice HNSW (`FT.CREATE ... VECTOR HNSW`) com campos `TAG` para `filter_sig` e `cache_kind` (`search` ou `ask`), resolvendo consultas por similaridade em **uma única chamada `FT.SEARCH KNN 1`** com expiração nativa via `EXPIRE`.

No endpoint `/ask`, o cache armazena a resposta final gerada (`cache_kind="ask"`). Quando ocorre hit semântico, a resposta com citações retorna diretamente com `llm_called=false`, economizando custo real de tokens e latência de inferência.

### ADR-03: Ciclo de vida atômico de chunks (`parent_id`)
Todo ponto gravado no Qdrant armazena `doc_id` e `parent_id` com índices de payload (`KEYWORD`).
- Ao reindexar um documento (`POST /documents` ou `POST /documents/upload`), `delete_by_parent(doc.id)` remove todos os chunks anteriores daquele documento antes de gravar os novos — eliminando chunks órfãos quando um documento encolhe.
- `DELETE /documents/{id}` usa filtro `should=[doc_id == id, parent_id == id]`, permitindo apagar tanto um chunk específico (`manual:chunk-0`) quanto o documento completo (`manual`) em uma operação atômica.

### ADR-04: Rate limiting distribuído, proxies reversos e histogramas Prometheus
- O `RedisRateLimiter` usa Sorted Sets (`ZREMRANGEBYSCORE` + `ZCARD` + `ZADD` + `PEXPIRE`), garantindo a mesma janela deslizante entre todas as réplicas.
- `TRUST_PROXY_HEADERS=true` lê o IP original do cabeçalho `X-Forwarded-For` atrás de load balancers/reverse proxies.
- `/metrics` expõe histogramas completos (`rag_http_request_duration_seconds_bucket`) compatíveis com `histogram_quantile(0.95, ...)` no Prometheus/Grafana.

### ADR-05: Trade-offs conhecidos
- **First-boot dos modelos ONNX:** o primeiro start com `EMBEDDING_PROVIDER=fastembed` e `RERANKER_PROVIDER=fastembed` baixa os pesos quantizados (~800 MB no total) para o volume `fastembed_cache`; reinícios subsequentes carregam direto do disco.
- **Invalidação de cache na escrita:** `POST /documents` e `DELETE /documents/{id}` limpam o índice de cache (`FT.DROPINDEX ... DD` + recriação) para priorizar frescor imediato dos dados sobre taxa de hit em cenários de escrita intensa.
- **Execução síncrona em threadpool FastAPI:** endpoints `def` rodam no threadpool do AnyIO sem bloquear o event loop, mantendo clientes `qdrant-client`, `redis-py` e `fastembed` (CPU-bound ONNX) simples e previsíveis.
