# Segurança

## Como relatar uma vulnerabilidade

Não abra uma issue pública. Use o [relato privado do GitHub](https://github.com/Erdeson-Monteiro/enterprise-rag-engine/security/advisories/new) e inclua o impacto, os passos para reproduzir e a versão ou o commit.

Só a versão mais recente da branch `main` recebe correções.

## O que considerar antes de publicar a API

- **Autenticação.** Uma única chave dá acesso a tudo. Não há usuários nem permissões por documento, e os filtros de metadados não são autorização.
- **Rotas abertas.** `/health`, `/health/live`, `/metrics` e `/docs` não pedem a chave. Restrinja-as no proxy se a API ficar exposta à internet.
- **Dados no Redis.** O cache guarda perguntas, trechos e respostas por até uma hora, conforme `SEMANTIC_CACHE_TTL_SECONDS`. Trate o Redis como parte da base de documentos.
- **Provedores externos.** Com OpenAI ou outro serviço remoto, as perguntas e os trechos encontrados são enviados a ele. Se os embeddings também forem remotos, os documentos inteiros.
- **Injeção de prompt.** O LLM é instruído a tratar as fontes como dados, e um documento não consegue fechar o próprio bloco no prompt. Isso reduz o risco, mas não o elimina: indexe só conteúdo em que você confia.
- **Docker Compose.** Qdrant e Redis sobem sem senha e, por isso, só aceitam conexões da própria máquina. Em produção, use credenciais e TLS com `QDRANT_URL`, `QDRANT_API_KEY` e `REDIS_URL`, e deixe o Redis sem persistência.
