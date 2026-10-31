# Enterprise RAG Engine

> **Hybrid retrieval infrastructure for reliable enterprise AI.**

Uma base profissional para aplicações **Retrieval-Augmented Generation (RAG)**,
com busca híbrida, cache semântico, API tipada e uma trilha clara de evolução
para produção.

[![CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

## Por que este projeto existe?

Aplicações corporativas de IA precisam recuperar contexto relevante com baixa
latência, reduzir chamadas redundantes ao modelo e manter uma fronteira clara
entre protótipo e produção. Este projeto concentra esses fundamentos em uma API
pequena, testável e pronta para crescer.

## Capacidades

- **Busca híbrida:** combina similaridade vetorial com BM25 lexical.
- **Tokenização multilíngue:** normaliza caixa e acentos, funcionando bem com
  consultas em português.
- **Cache semântico:** reutiliza resultados de consultas equivalentes e corrige
  automaticamente a quantidade solicitada em `top_k`.
- **API confiável:** contratos Pydantic v2, validação de payload e OpenAPI.
- **Operação observável:** health check, request ID e logging de latência.
- **Execução reproduzível:** ambiente local, Docker Compose e CI no GitHub Actions.
- **Segurança básica:** imagem Docker executada como usuário não-root e segredos
  fora do versionamento.

## Arquitetura

```text
Client
  │
  ▼
FastAPI ───────────────► Request ID + validation + OpenAPI
  │
  ├──► Semantic Cache ──► resposta rápida para consultas semelhantes
  │
  └──► Hybrid Search
         ├──► Vector similarity (deterministic local embeddings)
         └──► BM25 lexical ranking
                    │
                    ▼
              Ranked documents
```

O núcleo atual usa armazenamento em memória para manter o projeto simples de
executar e testar. Qdrant e Redis já estão declarados no Compose como a próxima
camada de persistência; eles não são apresentados como ativos no fluxo atual.

## Comece em menos de dois minutos

### Execução local

```bash
git clone https://github.com/Erdeson-Monteiro/enterprise-rag-engine.git
cd enterprise-rag-engine

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env

uvicorn app.main:app --reload
```

Abra <http://localhost:8000/docs> para a documentação interativa.

### Docker Compose

```bash
cp .env.example .env
docker compose up -d --build
docker compose ps
```

Logs da API:

```bash
docker compose logs -f api
```

Encerrar o ambiente:

```bash
docker compose down
```

## Uso da API

### Indexar documentos

```bash
curl -X POST http://localhost:8000/documents \
  -H 'Content-Type: application/json' \
  -d '{
    "documents": [
      {
        "id": "policy-1",
        "text": "A política de segurança corporativa exige autenticação multifator.",
        "metadata": {"source": "security", "department": "it"}
      }
    ]
  }'
```

Resposta:

```json
{
  "ingested": 1,
  "total_documents": 1
}
```

### Pesquisar contexto

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"seguranca corporativa","top_k":5}'
```

Resposta:

```json
{
  "results": [
    {
      "id": "policy-1",
      "text": "A política de segurança corporativa exige autenticação multifator.",
      "score": 0.812345,
      "metadata": {"source": "security", "department": "it"}
    }
  ],
  "cache_hit": false
}
```

### Verificar saúde

```bash
curl http://localhost:8000/health
```

## Qualidade e desenvolvimento

Instalar ferramentas:

```bash
make install
```

Executar a validação completa:

```bash
make check
```

Comandos individuais:

```bash
make lint       # Ruff
make test       # Pytest
make format     # Ruff formatter
```

O pipeline de CI executa lint e testes em todo push para `main` e pull request.

## Configuração

Copie `.env.example` para `.env` e ajuste os valores conforme o ambiente:

| Variável | Padrão | Uso |
|---|---:|---|
| `APP_ENV` | `development` | Ambiente da aplicação |
| `SEMANTIC_CACHE_THRESHOLD` | `0.92` | Similaridade mínima para cache |
| `VECTOR_SIZE` | `384` | Dimensão do embedding local |
| `QDRANT_HOST` | `localhost` | Host reservado para persistência vetorial |
| `QDRANT_PORT` | `6333` | Porta reservada do Qdrant |
| `REDIS_HOST` | `localhost` | Host reservado para cache persistente |
| `REDIS_PORT` | `6379` | Porta reservada do Redis |
| `OPENAI_API_KEY` | vazio | Reservada para integração futura com LLM |

## Roadmap enterprise

- [x] API FastAPI com contratos tipados
- [x] Busca híbrida BM25 + vetorial
- [x] Cache semântico
- [x] Testes automatizados e CI
- [x] Docker e healthchecks
- [ ] Persistência real no Qdrant
- [ ] Cache distribuído com Redis
- [ ] Embeddings de produção
- [ ] Reranking com Cross-Encoder
- [ ] Endpoint de geração com OpenAI/Ollama
- [ ] Autenticação, autorização e rate limiting
- [ ] Métricas Prometheus e tracing OpenTelemetry
- [ ] Testes de carga, avaliação de relevância e deploy cloud

## Estrutura do projeto

```text
app/
├── cache.py       # cache semântico
├── config.py      # configurações por ambiente
├── embeddings.py  # embeddings determinísticos locais
├── main.py        # aplicação e endpoints FastAPI
├── retrieval.py   # busca híbrida
└── schemas.py     # contratos da API
tests/
└── test_api.py    # testes de integração da API
```

## Contribuição e segurança

Leia [CONTRIBUTING.md](CONTRIBUTING.md) antes de abrir um pull request. Para
vulnerabilidades, siga o processo privado descrito em [SECURITY.md](SECURITY.md).
Nunca envie `.env`, chaves de API ou dados corporativos para o repositório.

## Licença

Distribuído sob a licença [MIT](LICENSE).

## Referências

- [Visão completa da arquitetura](enterprise_rag_engine.md)
- [Documentação interativa da API](http://localhost:8000/docs)
- [Ações de CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions)
