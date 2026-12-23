.PHONY: install lint format typecheck test check docker-cpu docker-gpu tf-validate clean

IMAGE_TAG ?= 3.0.0

install:
	uv sync --extra train

lint:
	uv run ruff check src/ scripts/ tests/

format:
	uv run ruff format src/ scripts/ tests/

typecheck:
	uv run mypy src/

test:
	uv run pytest -q --cov=src --cov-report=term-missing

check: lint typecheck test tf-validate

docker-cpu:
	docker build --target cpu -t compcars-cpu:$(IMAGE_TAG) .

docker-gpu:
	docker build --target gpu -t compcars-gpu:$(IMAGE_TAG) .

tf-validate:
	terraform fmt -check -recursive infra/terraform/
	terraform -chdir=infra/terraform validate

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage dist build *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
