# Enterprise RAG Engine

[![CI](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/actions/workflows/ci.yml)
[![Python 3.11 a 3.14](https://img.shields.io/badge/python-3.11%20a%203.14-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-green.svg)](LICENSE)

API que responde perguntas sobre os seus documentos e cita de onde tirou cada resposta (RAG). Ela indexa PDF, Markdown e texto, encontra os trechos relevantes com busca híbrida e reranking e monta a resposta a partir deles.

Os modelos de busca rodam em CPU, na própria máquina e sem chave de API. Por padrão, a resposta é um recorte das fontes; para um texto redigido por LLM, basta configurar OpenAI (ou um serviço compatível) ou Ollama.

```bash
curl -s localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"query": "O que preciso para acessar a VPN?"}'
```

```jsonc
{
  "answer": "O acesso à VPN corporativa e aos ambientes AWS de produção exige autenticação multifator (MFA) com chave de hardware FIDO2/YubiKey ou aplicativo TOTP aprovado pela equipe de segurança. [1]",
  "citations": [{ "index": 1, "document_id": "sec-mfa-vpn", "score": 0.765628, "metadata": { "department": "security", "topic": "auth" } }],
  "sources": [/* trechos completos, com a nota de cada sinal da busca */],
  "cache_hit": false,
  "llm_called": false,
  "provider": "extractive",
  "latency_ms": 1822.49
}
```

## Destaques

- **Busca híbrida dentro do Qdrant.** Embeddings multilíngues e BM25 com radicalização em português, combinados por RRF no próprio servidor. As réplicas da API não guardam índice.
- **Reranking com cross-encoder.** Coloca o documento certo em primeiro lugar em 47 das 48 perguntas do [benchmark](#relevância). Sem ele, são 37.
- **Sabe dizer "não encontrei".** Quando nenhum trecho atinge a relevância mínima, a resposta diz isso e o LLM nem é chamado.
- **Cache semântico com segunda verificação.** Uma pergunta reescrita volta em cerca de 20 ms. Só que "erro ERR-5042" e "erro ERR-5048" são 99% similares para o modelo e têm respostas diferentes, então o cache também compara códigos, números, siglas e termos de contraste antes de reaproveitar.
- **Falhas previsíveis.** Sem Redis, a API continua respondendo, sem cache. Sem Qdrant, devolve 503 e volta sozinha quando ele volta. Todo erro vai para os logs em JSON, com o id da requisição, e para as métricas do Prometheus.

## Como funciona

```mermaid
flowchart TD
    Doc["PDF, Markdown ou texto"] --> Chunk["Divisão em trechos"]
    Chunk --> Emb["Embedding denso e BM25"]
    Emb --> Qdrant[("Qdrant")]

    Ask["Pergunta"] --> Cache{"Pergunta equivalente<br/>no cache?"}
    Cache -->|"não"| Search["Busca densa e BM25,<br/>fundidas por RRF"]
    Qdrant --> Search
    Search --> Rerank["Cross-encoder reordena<br/>os 20 melhores trechos"]
    Rerank --> Relevant{"Algum trecho<br/>relevante?"}
    Relevant -->|"sim"| LLM["LLM ou extração<br/>de frases"]
    LLM --> Answer["Resposta com citações"]
    Cache -->|"sim"| Answer
    Relevant -->|"não"| None["Não encontrei"]
```

As decisões de projeto e seus custos estão em [docs/architecture.md](docs/architecture.md).

## Como rodar

A API usa cerca de 2 GB de memória. A primeira inicialização baixa 800 MB de modelos; as seguintes levam poucos segundos.

### Com Docker

```bash
git clone https://github.com/Erdeson-Monteiro/enterprise-rag-engine.git
cd enterprise-rag-engine
docker compose up --build --detach --wait
python3 scripts/seed.py   # indexa 50 documentos de exemplo
```

Sobe a API, o Qdrant e o Redis Stack, acessíveis só a partir da própria máquina. A documentação interativa fica em <http://localhost:8000/docs>.

### Sem Docker

Com o [uv](https://docs.astral.sh/uv/) instalado, nada mais precisa estar rodando. O Qdrant funciona embutido no processo e o cache fica em memória, então os dados somem quando a API para.

```bash
uv sync
uv run uvicorn app.main:app
uv run python scripts/seed.py   # em outro terminal
```

### Em produção

Copie [.env.example](.env.example) para `.env` e ajuste pelo menos:

| Variável | Para quê |
|---|---|
| `APP_ENV=production` | Impede a API de subir sem `API_KEY` |
| `API_KEY` | Exige o cabeçalho `X-API-Key` em todas as rotas de dados |
| `LLM_PROVIDER` | `openai` ou `ollama`, para respostas redigidas |
| `QDRANT_URL`, `QDRANT_API_KEY`, `REDIS_URL` | Servidores com TLS e senha |
| `TRUST_PROXY_HEADERS=true` | Atrás de um proxy reverso, para limitar cada cliente e não o proxy |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | O padrão, 120 por IP, é mais do que o cross-encoder aguenta em CPU |

## API

| Método | Rota | O que faz |
|---|---|---|
| `POST` | `/documents` | Indexa documentos em JSON e substitui as versões anteriores |
| `POST` | `/documents/upload` | Indexa um arquivo `.pdf`, `.md`, `.markdown` ou `.txt` |
| `GET` | `/documents/{id}` | Devolve um documento e seus trechos |
| `DELETE` | `/documents/{id}` | Remove um documento |
| `POST` | `/search` | Devolve os trechos mais relevantes, com a nota de cada sinal |
| `POST` | `/ask` | Responde com citações |
| `POST` | `/ask/stream` | O mesmo, em Server-Sent Events: `sources`, `token` e, no fim, `done` ou `error` |
| `DELETE` | `/cache` | Invalida o cache semântico |
| `GET` | `/health` | Estado das dependências; 503 quando o Qdrant está fora |
| `GET` | `/health/live` | Diz só se o processo está de pé |
| `GET` | `/metrics` | Métricas do Prometheus |

```bash
# Enviar um arquivo com metadados
curl -s localhost:8000/documents/upload \
  -F 'file=@politica.pdf' -F 'metadata_json={"department": "security"}'

# Buscar só nos documentos de um departamento
curl -s localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "descanso anual remunerado", "top_k": 3, "filters": {"department": "hr"}}'

# Receber a resposta em partes
curl -sN localhost:8000/ask/stream -H 'Content-Type: application/json' \
  -d '{"query": "O que preciso para acessar a VPN?"}'
```

## Relevância

O benchmark usa o mesmo código da API sobre 50 documentos e 48 perguntas em português, escritos para este projeto. As perguntas se dividem em três grupos: códigos e siglas exatos, temas com documentos muito parecidos entre si e paráfrases quase sem palavras em comum com o texto.

| Modo | Recall@1 (IC 95%) | Recall@3 | R@1 códigos | R@1 parecidos | R@1 paráfrases | p50 |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0,708 (0,57 a 0,82) | 0,833 | 1,000 | 0,875 | 0,250 | 1 ms |
| Denso | 0,812 (0,68 a 0,90) | 0,938 | 0,875 | 0,812 | 0,750 | 8 ms |
| Híbrido ponderado | 0,771 (0,63 a 0,87) | 0,958 | 1,000 | 0,875 | 0,438 | 9 ms |
| Híbrido RRF | 0,771 (0,63 a 0,87) | 0,938 | 0,938 | 0,875 | 0,500 | 10 ms |
| **Híbrido RRF + cross-encoder** | **0,979 (0,89 a 1,00)** | **1,000** | **1,000** | **1,000** | **0,938** | **2,1 s** |

Latências em um notebook com Intel Core i5-13420H, sem GPU.

- **A fusão sozinha não supera o modo denso.** O papel dela é levar o documento certo até o cross-encoder: ele está entre os 10 primeiros em 48 das 48 perguntas, contra 47 no denso e 43 no BM25.
- **O cross-encoder responde por quase toda a latência.** Com `RERANK_CANDIDATES=10`, o p50 cai para 1,2 s sem perda neste corpus. O padrão é 20 porque bases reais são bem maiores que 50 documentos.
- **Perguntas sem resposta:** 20 de 24 são recusadas antes do LLM. Entre as 48 que têm resposta, 43 chegam ao LLM com a fonte certa.

Os resultados de recall são os mesmos no Qdrant embutido e em um servidor 1.20.4. Para reproduzir, rode `make eval`.

### O cache troca respostas?

Medimos com 100 pares de perguntas parecidas, metade com a mesma resposta e metade com respostas diferentes:

| | Só com o limiar de similaridade | Com a verificação léxica |
|---|---:|---:|
| Respostas trocadas, em 50 pares | 12 | 1 |
| Reaproveitamentos corretos, em 50 pares | 43 | 40 |

O caso que passa é a troca de um verbo comum: "prazo para **contestar** uma multa" e "prazo para **pagar** uma multa".

## Limites conhecidos

- **O benchmark é pequeno.** Além disso, o corte de relevância e a verificação do cache foram ajustados em parte com esses mesmos dados. Meça com os seus documentos antes de confiar nos números.
- **O cache ainda pode errar**, como mostrado acima. Se isso for inaceitável no seu caso, use `CACHE_BACKEND=none`.
- **Não há controle de acesso por documento.** Quem tem a chave da API consulta tudo, e os filtros de metadados não são autorização.
- **A ingestão é síncrona.** São cerca de 40 trechos por segundo na mesma máquina, com limite de 500 mil caracteres por requisição.
- **Atualizações simultâneas do mesmo documento não são serializadas** e podem deixar trechos das duas versões até a próxima ingestão.
- **PDFs digitalizados precisam de OCR** antes do envio.

## Desenvolvimento

```bash
uv sync                  # instala as versões travadas no uv.lock
make check               # lint, tipos e testes unitários, sem rede
make test-integration    # Qdrant e Redis reais: docker compose up -d qdrant redis
make eval                # benchmark com os modelos reais, em alguns minutos
```

O CI roda tudo isso, com os testes unitários nos Pythons 3.11 a 3.14, e ainda sobe a stack completa com Docker. Ele falha se o Recall@1 cair abaixo de 0,90 ou se o cache trocar mais respostas do que hoje.

Veja também [como contribuir](CONTRIBUTING.md), [como relatar uma vulnerabilidade](SECURITY.md) e o [histórico de mudanças](CHANGELOG.md).

## Licença

[MIT](LICENSE)
