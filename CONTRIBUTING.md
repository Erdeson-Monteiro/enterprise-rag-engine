# Como contribuir

Obrigado pelo interesse! Para mudanças grandes, abra uma issue antes, para combinarmos o caminho.

## Ambiente

Você precisa do [uv](https://docs.astral.sh/uv/) e, para os testes de integração, do Docker.

```bash
uv sync
make check
```

`make check` roda lint, verificação de tipos e os testes unitários, sem rede e em menos de um minuto. Rode `make` para ver os outros comandos.

## Antes de abrir o pull request

- `make check` passa. A cobertura mínima é de 90%.
- Correções de bug trazem um teste que falha sem elas.
- Mudou algo em Qdrant, Redis ou nos modelos? Rode também `docker compose up -d qdrant redis` e `make test-integration`.
- Mudou busca, reranking ou cache? Inclua no pull request o resultado de `make eval` antes e depois.
- Dependência nova ou atualizada? Rode `uv lock` e inclua o `uv.lock` no commit.

As mensagens de commit seguem [Conventional Commits](https://www.conventionalcommits.org/pt-br/), como `fix(cache): recusa perguntas com códigos diferentes`.

Código, nomes e comentários ficam em inglês. Documentação, issues e pull requests, em português.

Nunca inclua `.env`, chaves ou dados reais de empresas ou clientes, nem em testes.
