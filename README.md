# DocGraph

Self-verifying Agentic RAG for engineering documentation (Markdown guides, OpenAPI specs, ADRs, and runbooks), built on FastAPI, LangGraph, and PostgreSQL (`pgvector` + FTS), with an automated LLM-as-a-Judge eval suite for CI.

## Quickstart

### Run with Docker Compose

```bash
cp .env.example .env
# Add OPENAI_API_KEY in .env (or set LLM_PROVIDER=anthropic / ollama)
docker compose up --build -d
```

Index the sample documentation and query the API:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/v1/ingest \
  -H "Content-Type: application/json" \
  -d '{"project_id": "paypulse", "directory_path": "sample_docs", "force_reindex": true}'
```

Open Swagger UI at `http://localhost:8000/docs`, or use the CLI client (streams SSE live):

```bash
uv run agentic-rag ingest ./docs --project blokheads --prune
uv run agentic-rag update ./docs/auth.md --project blokheads --base-dir ./docs
uv run agentic-rag watch ./docs --project blokheads
uv run agentic-rag projects
uv run agentic-rag ask "What causes ERR_4092 and how do SREs replay webhooks.dlq.v2?" --project paypulse
uv run agentic-rag chat --project paypulse
```

To run completely offline with local Ollama models:

```bash
docker compose --profile ollama up --build -d
```

### Local Development

Requires Python 3.12+, `uv`, and `ripgrep` (`rg`).

```bash
uv sync --extra dev
uv run ruff check src evals tests
uv run mypy src evals
uv run pytest -v
```

---

## How It Works

```mermaid
flowchart TD
    Start(("START")) --> Analyze["analyze_query<br/>(Router & Sub-Queries)"]
    Analyze -- "ambiguous" --> Clarify["request_clarification"] --> EndNode(("END"))
    Analyze -- "retrieve" --> Retrieve["retrieve_and_rerank<br/>(pgvector + FTS -> RRF -> Rerank)"]
    Retrieve --> Grade["grade_retrieval<br/>(Fast-LLM CRAG Grader)"]
    Grade -- "sufficient" --> Generate["generate_answer<br/>(Inline Citations)"]
    Grade -- "insufficient & retry < max_retries" --> Rewrite["rewrite_query"] --> Retrieve
    Grade -- "retry limit hit" --> Abstain["abstain<br/>(Controlled Abstention)"] --> EndNode
    Generate --> Guard["verify_groundedness<br/>(Claim Audit)"]
    Guard -- "grounded" --> Finalize["finalize_answer"] --> EndNode
    Guard -- "ungrounded & gen_retry < 1" --> Generate
    Guard -- "still ungrounded" --> Abstain
```

1. **Deterministic ingestion (no LLM calls):** Markdown files are split along heading boundaries without breaking fenced code blocks or tables. OpenAPI 3.x specs are split per `(path, method)` operation with local `$ref` schemas expanded inline. Exact and cosine near-duplicates (`>= 0.95`) are filtered before indexing.
2. **Hybrid search:** PostgreSQL stores `pgvector` HNSW embeddings alongside a generated `tsvector` (`simple` dictionary for exact identifiers like `ERR_4092`, `POST /v2/webhooks`, `--replay-dlq`, plus `english` for stemmed prose). Results are merged with Reciprocal Rank Fusion (RRF) and reranked.
3. **Self-verification loop:** A fast model grades retrieval quality (CRAG). If evidence is missing, the graph rewrites the query up to `max_retries = 2`. Before returning an answer, a separate groundedness check verifies every claim and parameter against retrieved chunks. If evidence is still missing or ungrounded, DocGraph explicitly abstains instead of guessing.

---

## Architectural Decisions

### Why raw source code is NOT vectorized
Raw source code is a dependency graph, not prose. Embedding source files into a vector index creates two problems:
1. **Weak exact-symbol precision:** Semantic search blurs similar symbols (`ERR_4091` vs. `ERR_4092`, `createWebhook` vs. `deleteWebhook`), whereas `ripgrep`, AST, and LSP return exact matches.
2. **Constant index drift:** Code changes every commit, so stale embeddings point the agent at outdated signatures.

DocGraph only vectorizes docs, OpenAPI specs, ADRs, and runbooks. When code lookup is needed, the MCP server exposes a read-only `grep_source_code` tool backed by `ripgrep`.

### Why PostgreSQL (`pgvector` + FTS) instead of a separate vector DB
One PostgreSQL 16 instance handles dense vector search, full-text keyword search, metadata filters, ACID upserts, and LangGraph's `AsyncPostgresSaver` thread checkpoints. No second database to sync or operate.

### Why deterministic Python chunking
Running an LLM during ingestion makes indexing slow, expensive, and non-deterministic. Structure-aware Python parsers for Markdown and OpenAPI keep code blocks, tables, and endpoint schemas intact and re-index in milliseconds.

### Why hard retry caps and abstention
Unbounded agent loops burn latency and token budget. Both retrieval retries (`max_retries = 2`) and regeneration retries (`max_generation_retries = 1`) are strictly capped. When the docs do not cover a question, the API returns `status: "abstained"` with the exact reason.

---

## API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /health` | Readiness check (PostgreSQL, `pgvector`, indexed chunk count, active providers) |
| `POST /v1/ingest` | Deterministic directory ingestion scoped to `project_id` |
| `GET /v1/projects` | List indexed project namespaces with file and chunk counts |
| `DELETE /v1/projects/{project_id}` | Remove all chunks belonging to a project |
| `GET /v1/documents` | List indexed files filtered optionally by `project_id` and `doc_type` |
| `DELETE /v1/documents/{source_file}` | Remove chunks for a file inside `project_id` |
| `POST /v1/chat` | Synchronous query scoped optionally to `project_id` with citations and metrics |
| `POST /v1/chat/stream` | SSE stream (`status`, `retrieval`, `token`, `citations`, `done`, `error`) |
| `GET /v1/threads/{thread_id}` | Read checkpointed conversation turns from PostgreSQL |

---

## MCP Integration (Claude Code / Codex / Cursor)

DocGraph ships with a standalone MCP server (`agentic-rag-mcp`) that connects directly to PostgreSQL + `pgvector` (no separate FastAPI server needed). One MCP server supports multiple isolated projects via `project_id`.

Available MCP tools and prompts:
- Prompt `/ingest-docs`: Guided workflow that asks for `project_id` (e.g., `blokheads`) and docs folder path, then runs incremental ingestion directly via MCP.
- Prompt `/update-document`: Guided workflow to update or delete a single edited document inside a project without re-indexing unchanged files.
- `ingest_docs(directory_path, project_id, force_reindex, prune_deleted)`: Incrementally sync a local docs folder (skips unchanged files automatically).
- `update_document(file_path, project_id, base_dir, force)`: Incrementally re-index or delete a single file.
- `list_projects()` / `delete_project(project_id)`: Inspect or clean up indexed project namespaces.
- `search_technical_docs(query, project_id, doc_type, top_k)`: Hybrid RRF retrieval + reranking scoped to a project.
- `ask_technical_docs(query, project_id, thread_id)`: Full LangGraph CRAG workflow with inline citations.
- `grep_source_code(pattern, root_dir, glob)`: Read-only `ripgrep` over raw source code.

```json
{
  "mcpServers": {
    "docgraph": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/DocGraph", "agentic-rag-mcp"],
      "env": {
        "DATABASE_URL": "postgresql://postgres:postgres@localhost:5432/docgraph",
        "OPENAI_API_KEY": "sk-...",
        "CODE_GREP_ROOT": "."
      }
    }
  }
}
```

---

## Evaluations & CI Quality Gate

The `evals/` module benchmarks **DocGraph** against a **Naive RAG baseline** (dense-only top-3, no FTS/RRF, no reranker, no CRAG, no abstention) on 25 questions in `evals/gold_set.yaml`:
- **9 exact lookups** (error codes, endpoints, CLI flags, runbook commands)
- **8 multi-hop questions** (synthesizing facts across 2+ files)
- **8 unanswerable traps** (testing controlled abstention)

```bash
# Deterministic offline run (zero API cost, runs on every PR in CI)
uv run agentic-rag-eval --offline

# Live LLM-as-a-Judge run (uses provider configured in .env)
uv run agentic-rag-eval
```

The runner writes `evals/reports/latest_report.md` and `evals/reports/latest_report.json` and exits with code `1` if any threshold in `evals/thresholds.yaml` fails.

### Live Benchmark (`gpt-4o-mini` / `gpt-4o` + `text-embedding-3-small`, 25 cases)

| Metric | Naive RAG Baseline | DocGraph | Delta | CI Threshold | Status |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Faithfulness | 0.972 | **0.980** | +0.008 | >= 0.90 | PASS |
| Answer Relevancy | 0.940 | **0.920** | -0.020 | >= 0.85 | PASS |
| Context Recall | 0.900 | **0.960** | +0.060 | >= 0.85 | PASS |
| Refusal Accuracy | 0.680 | **0.920** | +0.240 | >= 0.90 | PASS |
| Avg Cost / Query (USD) | $0.00014 | $0.00521 | +$0.00506 | <= $0.050 | PASS |
| p50 Latency (ms) | 1810.8 | 10114.2 | +8303.5 | n/a | n/a |
| p95 Latency (ms) | 3812.9 | 14570.9 | +10758.1 | <= 35000.0 | PASS |
