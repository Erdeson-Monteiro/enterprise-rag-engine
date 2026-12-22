# Histórico de mudanças

O formato segue o [Keep a Changelog](https://keepachangelog.com/pt-BR/1.1.0/) e as versões, o [Versionamento Semântico](https://semver.org/lang/pt-BR/).

## [1.0.0] - Não publicada

Primeira versão.

- Ingestão de JSON, PDF, Markdown e texto, com divisão em trechos.
- Busca densa, BM25 e híbrida no Qdrant, com filtros por metadados e reranking por cross-encoder.
- Respostas com citações, por extração, OpenAI ou Ollama, também em streaming.
- Cache semântico em memória ou no Redis, com verificação léxica.
- Chave de API, limite de requisições, logs em JSON e métricas do Prometheus.
- Benchmark em português de relevância, recusa de perguntas sem resposta e segurança do cache.
