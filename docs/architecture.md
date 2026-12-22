# Arquitetura

Este documento explica como o projeto está organizado, por que cada escolha foi feita e o que ela custa. Para instalar e usar, veja o [README](../README.md).

## Módulos

| Módulo | Responsabilidade |
|---|---|
| [main.py](../app/main.py) | Monta a aplicação, define as rotas e traduz erros para HTTP |
| [middleware.py](../app/middleware.py) | Id da requisição, limite de tamanho, limite de requisições, métricas e log de acesso |
| [pipeline.py](../app/pipeline.py) | Fluxo de `/search`, `/ask` e `/ask/stream`: cache, busca, corte de relevância e LLM |
| [retrieval.py](../app/retrieval.py) | Transforma documentos em trechos indexados e perguntas em trechos ordenados |
| [stores.py](../app/stores.py) | Qdrant: gravação, filtros, busca híbrida e verificação da coleção |
| [embeddings.py](../app/embeddings.py), [reranker.py](../app/reranker.py), [generation.py](../app/generation.py) | Modelos locais, OpenAI e Ollama |
| [cache.py](../app/cache.py), [query_guard.py](../app/query_guard.py) | Cache semântico e a verificação léxica que confirma cada acerto |
| [security.py](../app/security.py) | Chave de API, limite de requisições e IP do cliente |
| [resilience.py](../app/resilience.py), [http_client.py](../app/http_client.py), [redis_client.py](../app/redis_client.py) | Erros de dependência, disjuntor, novas tentativas e tempos limite |
| [config.py](../app/config.py), [schemas.py](../app/schemas.py) | Variáveis de ambiente e contratos da API |

Embeddings, reranker, LLM, armazenamento, cache e limitador são interfaces `Protocol`. `create_app` aceita qualquer uma delas pronta, e é assim que os testes injetam falhas.

## O caminho de uma pergunta

1. O middleware atribui um id à requisição e verifica o limite do cliente.
2. O pipeline lê a versão atual do corpus e calcula o embedding da pergunta uma única vez.
3. Se o cache tem uma resposta para uma pergunta equivalente, ela é devolvida.
4. Sem resposta pronta, os trechos vêm do cache de busca ou do Qdrant, que combina os modos denso e BM25.
5. O cross-encoder dá uma nota a 20 trechos. Os que ficam abaixo de `ASK_MIN_SCORE` são descartados.
6. Se sobrou algum, o LLM responde citando `[1]`, `[2]`. Se não, a API responde que não encontrou.
7. A resposta entra no cache com a versão lida no passo 2.

`/search` para no passo 5 e usa o corte pedido pelo cliente em `min_score`.

## Decisões

### 1. A busca híbrida acontece dentro do Qdrant

Cada trecho é um ponto com dois vetores nomeados: `dense` (cosseno) e `sparse` (BM25, com IDF calculado pelo servidor). Uma única chamada traz o ranking fundido por RRF e a nota de cada sinal, usada para explicar o resultado.

**Por quê:** um índice BM25 na memória da API ficaria diferente em cada réplica e teria de ser refeito a cada início.

**Custo:** a busca depende do Qdrant. Para desenvolvimento, testes e benchmark, o mesmo código usa o Qdrant embutido do cliente Python, que dá as mesmas notas e só difere na ordem de trechos empatados.

Na inicialização, a API confere a dimensão e o nome do modelo gravados na coleção e se recusa a subir se forem outros. Misturar vetores de modelos diferentes não gera erro nenhum, só resultados ruins.

### 2. Similaridade não basta para reaproveitar uma resposta

Embeddings de frases curtas são dominados pela estrutura da frase. "O que significa o erro ERR-5042" e a mesma pergunta com ERR-5048 têm similaridade de 0,99, acima de qualquer limiar utilizável.

Por isso, cada candidato do cache passa por uma [verificação léxica](../app/query_guard.py). Ela recusa o reaproveitamento quando as perguntas diferem em números, códigos, siglas, nomes, termos de contraste (mínimo e máximo, acima e abaixo) ou na ordem desses termos. Perguntas com mais de 300 caracteres só reaproveitam texto igual, porque o modelo ignora o fim de entradas longas.

**Custo:** alguns reaproveitamentos válidos se perdem, e trocas de verbos comuns ainda passam. Os números estão no [README](../README.md#o-cache-troca-respostas).

### 3. O cache é invalidado por versão

Toda entrada pertence a uma versão do corpus, guardada no Redis e comum a todas as réplicas. Uma escrita troca a versão, e as entradas antigas deixam de ser encontradas até expirarem.

**Por quê:** apagar as entradas não basta. Uma busca lenta, iniciada antes da atualização, gravaria um resultado velho logo depois da limpeza. Como ela usa a versão lida no início, o que grava fica inacessível.

**Custo:** qualquer escrita invalida o cache inteiro. Em bases que mudam o tempo todo, ele ajuda pouco. Se o Redis estiver inacessível no momento da escrita, a réplica que gravou refaz a invalidação na próxima requisição que atender depois que ele voltar. Até lá, as outras podem servir respostas antigas, no máximo pelo tempo de `SEMANTIC_CACHE_TTL_SECONDS`.

O Redis deve rodar sem persistência. Se ele voltasse de um snapshot antigo, voltariam também a versão anterior do corpus e as respostas já invalidadas.

A chave também inclui filtros, modelos, configuração de fusão e o prompt, para que uma mudança de configuração não reaproveite resultados antigos.

### 4. A versão nova é gravada antes de a antiga ser removida

Ao reindexar um documento, os trechos novos são gravados primeiro e só depois saem os que sobraram da versão anterior.

**Por quê:** na ordem inversa, uma falha no meio apaga o documento.

**Custo:** por um instante, uma busca pode encontrar trechos das duas versões. O mesmo acontece depois de uma falha, até a ingestão ser repetida. Duas atualizações simultâneas do mesmo documento não são serializadas.

### 5. Sem trecho relevante, o LLM não é chamado

A nota do cross-encoder mede relevância absoluta, então um corte fixo faz sentido. As notas de fusão só servem para ordenar; por isso, o corte é ignorado quando o reranker está desligado.

O valor 0,01 é baixo de propósito: é preferível mandar um trecho duvidoso ao LLM, que ainda pode dizer que não sabe, a recusar uma pergunta que tem resposta.

### 6. Só o Qdrant é indispensável

| Fora do ar | O que acontece |
|---|---|
| Redis | A busca segue sem cache, cada réplica limita requisições por conta própria e `/health` responde 200 com `degraded` |
| Qdrant | 503 com `Retry-After`; `/health` responde 503; `/health/live` e `/metrics` seguem funcionando |
| LLM ou API de embeddings | Até duas novas tentativas em falhas transitórias, depois 503; no streaming, um evento `error`, sem nova tentativa |

Um disjuntor evita que cada requisição espere o tempo limite de um Redis fora do ar: depois de uma falha, ele fica 5 segundos sem ser consultado.

Timeouts de leitura do LLM não são repetidos, já que a chamada pode ter sido processada e cobrada. Uma resposta interrompida no meio nunca entra no cache.

### 7. Rotas síncronas em um pool de threads

Os modelos usam CPU e os clientes de Qdrant e Redis são síncronos. As rotas são funções comuns, que o FastAPI executa em threads, e uma ingestão pesada não trava as demais requisições.

O limitador de requisições tem threads só para ele. Com o pool ocupado por buscas lentas, os excessos continuam sendo recusados na hora.

### 8. O limite de requisições é contado de forma atômica

Cada requisição se registra em um conjunto ordenado do Redis e lê a própria posição na mesma transação. Ler o total e gravar depois deixaria requisições simultâneas passarem do limite.

Atrás de um proxy, o IP do cliente vem do fim de `X-Forwarded-For`, contando `TRUSTED_PROXY_HOPS` posições. O começo do cabeçalho é escrito pelo próprio cliente e pode ser forjado.

## Métricas

| Métrica | O que mostra |
|---|---|
| `rag_http_requests_total`, `rag_http_request_duration_seconds` | Tráfego, erros e latência por rota |
| `rag_stage_duration_seconds` | Tempo em `embed_query`, `retrieve`, `rerank`, `generate` e `embed_documents` |
| `rag_cache_hits_total`, `rag_cache_misses_total`, `rag_cache_guard_rejections_total` | Aproveitamento do cache e reaproveitamentos recusados pela verificação |
| `rag_dependency_errors_total` | Falhas de `vector_store`, `cache`, `rate_limiter`, `llm` e `embeddings` |
| `rag_llm_calls_total`, `rag_llm_calls_saved_total` | Chamadas ao LLM e chamadas evitadas pelo cache |
| `rag_queries_total`, `rag_unanswered_total` | Perguntas recebidas e perguntas sem trecho relevante |
| `rag_ingested_documents_total`, `rag_ingested_chunks_total` | Volume de ingestão |
| `rag_indexed_chunks`, `rag_vector_store_up` | Tamanho da base e disponibilidade do Qdrant |

As rotas aparecem pelo modelo (`/documents/{document_id:path}`), e endereços inexistentes viram `unmatched`. Assim, o número de séries não cresce com o que os clientes inventam.

## Escala

- Cada processo carrega os três modelos e usa cerca de 1,8 GB. Mais réplicas funcionam desde que usem Qdrant e Redis externos; os modos em memória valem para um processo só.
- O cross-encoder define a vazão: cada busca sem cache ocupa todos os núcleos por cerca de 2 segundos. Reduzir `RERANK_CANDIDATES` é o ajuste de maior efeito.
- Se os filtros por metadados forem frequentes, liste as chaves em `QDRANT_METADATA_INDEXES` para que o Qdrant crie índices para elas.
