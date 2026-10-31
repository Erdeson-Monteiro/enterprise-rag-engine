# Enterprise RAG Engine (Hybrid Search & Semantic Cache)

Um sistema robusto de **Retrieval-Augmented Generation (RAG)** projetado para ambientes corporativos que exigem **baixa latência**, **controle rigoroso de custos de API** e **alta precisão na recuperação de dados**.

Este projeto resolve os principais gargalos de aplicações com LLM em produção ao implementar **Busca Híbrida** (relevância vetorial + correspondência por palavras-chave com BM25) e um **Cache Semântico** para evitar chamadas redundantes a APIs externas.

---

## 🏛 Arquitetura do Sistema

```
[ Usuário / API Client ]
         │
         ▼
 ┌───────────────┐
 │ FastAPI App   │ ──(Verifica Consulta)──► ┌────────────────────┐
 └───────┬───────┘                          │ Cache Semântico    │
         │                                  │ (Redis + Vector)   │
         │ (Se Cache MISS)                  └─────────┬──────────┘
         ▼                                            │
 ┌───────────────┐                                    │ (Hit: Retorna direto)
 │ Hybrid Search │                                    │
 │ Engine        │                                    ▼
 └───────┬───────┘                             [ Resposta Rápida ]
         ├───────────────────────┐
         ▼                       ▼
 ┌───────────────┐       ┌───────────────┐
 │ Qdrant Vector │       │ BM25 Sparse   │
 │ Database      │       │ Index (Text)  │
 └───────┬───────┘       └───────┬───────┘
         │                       │
         └───────────┬───────────┘
                     ▼
           ┌───────────────────┐
           │ Reranker (Cross-  │
           │ Encoder)          │
           └─────────┬─────────┘
                     ▼
           ┌───────────────────┐
           │ Context Building  │
           │ & Pydantic Schema │
           └─────────┬─────────┘
                     ▼
           ┌───────────────────┐
           │ LLM Generation    │
           │ (OpenAI / Ollama) │
           └───────────────────┘
```

---

## 🛠 Tech Stack

* **Linguagem & Backend:** Python 3.11+, FastAPI, Pydantic v2
* **Banco de Dados Vetorial:** Qdrant
* **Busca Lexical & Híbrida:** BM25 (rank-bm25) + Cross-Encoder Reranking
* **Caching:** Redis (Cache Semântico via simetria de embeddings)
* **Orquestração & Ingestão:** LangChain / LlamaIndex
* **Ambiente & Infra:** Docker, Docker Compose

---

## 🚀 Como Executar o Projeto

### Pré-requisitos

* Docker e Docker Compose instalados.
* Python 3.11+ (caso queira rodar localmente fora do container).

### Passo a Passo

1. **Clonar o repositório:**
   ```bash
   git clone <URL_DO_SEU_REPOSITORIO>
   cd <NOME_DO_REPOSITORIO>
   ```

2. **Configurar variáveis de ambiente:**
   Crie um arquivo `.env` na raiz do projeto com base no modelo:
   ```env
   OPENAI_API_KEY=sua_chave_aqui
   QDRANT_HOST=qdrant
   QDRANT_PORT=6333
   REDIS_HOST=redis
   REDIS_PORT=6379
   SEMANTIC_CACHE_THRESHOLD=0.92
   ```

3. **Subir o ambiente com Docker Compose:**
   ```bash
   docker compose up -d --build
   ```

4. **Acessar a documentação interativa:**
   Abra no seu navegador: `http://localhost:8000/docs`

---

## 📌 Padrão de Commits (Conventional Commits)

Para manter um histórico legível, padronizado e profissional no Git, utilize a especificação de **Conventional Commits**:

### Estrutura:
```text
<tipo>(<escopo opcional>): <descrição curta no imperativo>
```

### Tipos Permitidos:
* `feat`: Uma nova funcionalidade (ex: `feat(api): adiciona endpoint de busca híbrida`).
* `fix`: Correção de um bug (ex: `fix(cache): ajusta tempo de expiração do Redis`).
* `docs`: Alterações na documentação (ex: `docs: atualiza instruções do docker no README`).
* `style`: Formatação, ponto e vírgula ausente, sem alteração de código produtivo.
* `refactor`: Refatoração de código que não altera o comportamento externo.
* `test`: Adição ou correção de testes automatizados.
* `chore`: Atualização de tarefas de build, pacotes ou configurações sem alteração de código principal.

---

## 📄 Licença

Este projeto está sob a licença MIT. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.