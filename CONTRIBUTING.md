# Contributing

1. Create a focused branch from `main`.
2. Install development dependencies with `pip install -e ".[dev]"`.
3. Run `ruff check .` and `pytest -q`.
4. Use Conventional Commits, for example `feat(search): adiciona filtro por metadata`.
5. Open a pull request describing behavior, tests, and operational impact.

Never commit `.env`, API keys, customer data, or generated build artifacts.
