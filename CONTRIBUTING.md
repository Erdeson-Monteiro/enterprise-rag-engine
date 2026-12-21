# Contributing

Obrigado pelo interesse em contribuir com o **Enterprise RAG Engine**!

## Fluxo de contribuição

1. Crie uma branch focada a partir de `main` (ex.: `feat/cross-encoder-reranker`).
2. Instale as dependências de desenvolvimento:
   ```bash
   pip install -e ".[dev]"
   ```
3. Execute todas as validações locais antes de abrir o PR:
   ```bash
   make check
   ```
   Isso executa `ruff check`, `ruff format --check`, `mypy app`, `pytest --cov=app` (cobertura mínima de 85%) e `python -m eval.evaluate`.
4. Siga o padrão **Conventional Commits** (ex.: `feat(retrieval): adiciona suporte a filtros compostos`).
5. Abra um Pull Request descrevendo motivação, comportamento, testes adicionados e impacto operacional.

## Regras importantes

- Nunca versione `.env`, chaves de API, dados corporativos ou artefatos de build.
- Novas funcionalidades precisam incluir testes unitários e/ou de integração isolados.
- Alterações em busca ou ranking devem ser acompanhadas do comparativo gerado por `make eval`.
