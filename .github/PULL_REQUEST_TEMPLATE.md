## Descrição

Descreva de forma objetiva o problema resolvido ou a funcionalidade adicionada.

## Tipo de mudança

- [ ] Correção de bug (`fix`)
- [ ] Nova funcionalidade (`feat`)
- [ ] Refatoração (`refactor`)
- [ ] Testes ou avaliação (`test`)
- [ ] Documentação (`docs`)
- [ ] Infraestrutura / CI (`chore`)

## Checklist de qualidade

- [ ] `ruff check .` e `ruff format --check .` passando
- [ ] `mypy app` passando sem erros
- [ ] `pytest --cov=app` passando (>= 85% de cobertura)
- [ ] `python -m eval.evaluate` verificado (se alterou retrieval/reranking)
- [ ] Documentação atualizada (quando aplicável)
- [ ] Nenhum segredo ou `.env` incluído no diff
