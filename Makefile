.PHONY: install lint typecheck test up down ingest eval eval-offline mcp

install:
	uv sync --extra dev

lint:
	uv run ruff check src evals tests

format:
	uv run ruff format src evals tests

typecheck:
	uv run mypy src evals

test:
	uv run pytest -v

up:
	docker compose up --build -d

down:
	docker compose down

ingest:
	uv run agentic-rag ingest sample_docs --api-url http://localhost:8000

eval:
	uv run agentic-rag-eval --gold-set evals/gold_set.yaml --thresholds evals/thresholds.yaml --output-dir evals/reports

eval-offline:
	uv run agentic-rag-eval --offline --gold-set evals/gold_set.yaml --thresholds evals/thresholds.yaml --output-dir evals/reports

mcp:
	uv run agentic-rag-mcp
