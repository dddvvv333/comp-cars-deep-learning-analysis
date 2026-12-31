# Contributing

Thank you for contributing to **CompCars Deep Learning Analysis**.

## Development Setup

This project uses [`uv`](https://docs.astral.sh/uv/) and Python **3.12+**:

```bash
uv sync --extra train --extra manifold --extra tracking --extra explorer
uv run pre-commit install
```

## Coding Standards

- **Formatting & Linting:** `ruff` (`line-length = 88`, rules `E,F,W,I,D,UP,B,N,SIM`).
- **Docstrings:** Google-style docstrings for all public modules, classes, and functions.
- **Typing:** Strict `mypy src/` with no untyped defs.
- **Testing:** `pytest` must pass with **>= 95% coverage** on `src/`.
- **Stage separation:** Keep `src/utils/`, `src/evaluation/`, and Stage 2 CPU workflows (`manifold` + `tracking` extras) free of eager `torch` imports.

## Running Checks

```bash
make lint        # uv run ruff check src/ scripts/ tests/ app/
make typecheck   # uv run mypy src/
make test        # uv run pytest -q --cov=src --cov-report=term-missing
make tf-validate # terraform fmt -check & validate (local static check only)
make check       # run all checks above
```

## Branching & Commits

- Branch from the latest feature/release branch using descriptive prefixes: `feat/`, `fix/`, `refactor/`, `perf/`, `chore/`, `docs/`.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `chore:`, `refactor:`, `docs:`, `test:`).
- Keep commits focused and update `CHANGELOG.md` and tests alongside behavior changes.
