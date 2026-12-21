# Arquitetura e Decisões Técnicas (ADRs)

Este documento descreve a arquitetura real implementada no **Enterprise RAG Engine**, os contratos entre camadas e os trade-offs adotados para conciliar execução local simples com operação em produção.

---

## Visão geral de alto nível

```mermaid
flowchart TD
    Client["Client / App"] --> MW["FastAPI Middleware\n(Request-ID, Sliding-Window Rate Limit, JSON Logs, Prometheus Metrics)"]
    MW --> Auth["Optional X-API-Key Auth\n(constant-time compare)"]
    Auth --> Endpoints{"REST API"}

    Endpoints -->|POST /documents| Chunker["Sentence-aware Chunker\n(optional)"]
    Chunker --> Emb["Embedder Protocol\n(Hash | OpenAI | Ollama)"]
    Emb --> VStore["VectorStore Protocol\n(InMemory | Qdrant)"]
    Chunker --> BM25["BM25Okapi Lexical Index\n(accent-normalized)"]
    Chunker -->|invalidate| Cache

    Endpoints -->|POST /search & POST /ask| Cache["SemanticCache\n(InMemory LRU+TTL | Redis)\nFilter-scoped cosine lookup"]
    Cache -->|Hit| FastResp["Fast Response\n(cache_hit=true)"]
    Cache -->|Miss| Hybrid["HybridSearchEngine\n(Vector + BM25 + Weighted/RRF)"]
    Hybrid --> VStore
    Hybrid --> BM25
    Hybrid --> Rerank["Reranker Protocol\n(LexicalCrossReranker)"]
    Rerank -->|store top-100| Cache
    Rerank -->|/search| SearchResp["Ranked SearchResponse\n(with ScoreBreakdown)"]
    Rerank -->|/ask| LLM["LLMProvider Protocol\n(Extractive | OpenAI | Ollama)"]
    LLM --> AskResp["Grounded AskResponse\n(answer + citations + sources)"]
```

---

## Fronteiras e Injeção de Dependência

Cada infraestrutura crítica é isolada por um `Protocol` tipado e selecionada por variáveis de ambiente:

| Camada | Protocol | Implementação Local / Teste | Implementação Produção |
|---|---|---|---|
| Embeddings | `Embedder` (`app/embeddings.py`) | `HashEmbedding` (signed feature hashing: unigrams + bigrams + char 4-grams) | `OpenAIEmbedding` / `OllamaEmbedding` |
| Vector Store | `VectorStore` (`app/stores.py`) | `InMemoryVectorStore` | `QdrantVectorStore` (UUIDv5 determinístico + filtros nativos) |
| Cache Semântico | `CacheBackend` (`app/cache.py`) | `InMemoryCacheBackend` (LRU + TTL) | `RedisCacheBackend` (chaves por namespace + TTL `EX`) |
| Reranking | `Reranker` (`app/reranker.py`) | `LexicalCrossReranker` | Substituível por Cross-Encoder neural sem alterar a API |
| Geração RAG | `LLMProvider` (`app/generation.py`) | `ExtractiveLLMProvider` (determinístico com citações `[n]`) | `OpenAILLMProvider` / `OllamaLLMProvider` |

---

## Principais Decisões Arquiteturais (ADRs)

### ADR-01: Normalização multilíngue única entre embeddings, BM25 e reranker
Todos os componentes compartilham `app/text.py` (`NFKD` + remoção de acentos + `casefold`). Isso garante que consultas em português sem acento (ex.: `"seguranca"`) mantenham a mesma representação lexical e vetorial que documentos acentuados (`"segurança"`), evitando cache misses e perda de recall.

### ADR-02: Cache semântico escopado por filtros + cache de `top_k=100`
- **Isolamento por filtro:** o cache agrupa entradas pela assinatura canônica de `(filters, use_reranker)`. Uma busca restrita ao departamento `hr` nunca contamina resultados do departamento `it`.
- **Cache amplo (`top_k=100`):** uma busca inicial com `top_k=2` armazena o ranking completo no cache; chamadas equivalentes posteriores pedindo `top_k=10` recebem cache hit imediato sem precisar reconsultar o mecanismo de busca.
- **Invalidação segura:** qualquer `POST /documents` ou `DELETE /documents/{id}` invalida o cache automaticamente para impedir resultados obsoletos.

### ADR-03: Mapeamento determinístico de IDs no Qdrant
O Qdrant exige IDs inteiros ou UUIDs nos pontos. Para aceitar qualquer `document.id` de negócio (ex.: `policy-mfa-1`, `handbook:chunk-0`), o `QdrantVectorStore` gera um `UUIDv5` determinístico a partir do `document.id` e preserva o identificador original no payload (`doc_id`). Isso mantém `upsert`, `get` e `delete` idempotentes.

### ADR-04: Fusão híbrida configurável (Weighted e RRF) + Explainability
- **Weighted:** combina similaridade vetorial e BM25 normalizado (`0.65 / 0.35` por padrão).
- **RRF (Reciprocal Rank Fusion):** insensível à escala dos scores brutos, ideal quando embeddings densos de produção têm distribuição diferente do BM25.
- Cada `SearchResult` expõe `scores: { vector, lexical, fused, rerank }` para depuração e auditoria de relevância.

### ADR-05: Segurança e observabilidade de primeira classe
- `X-Request-ID` sanitizado contra log/header injection e propagado em todas as respostas e logs JSON estruturados.
- Rate limiting por janela deslizante por IP com cabeçalhos padrão (`X-RateLimit-Limit`, `X-RateLimit-Remaining`, `Retry-After`) e bypass para `/health` e `/metrics`.
- Autenticação opcional via `X-API-Key` comparada em tempo constante (`hmac.compare_digest`).
- Métricas Prometheus nativas em `/metrics` sem dependências pesadas adicionais.
