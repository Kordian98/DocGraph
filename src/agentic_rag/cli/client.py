"""Minimal CLI client supporting SSE streaming chat, multi-project ingestion, and health checks."""

import json
import uuid

import httpx
import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(
    name="docgraph",
    help="Minimal CLI client for the DocGraph Agentic Technical Docs RAG API.",
    no_args_is_help=True,
)
console = Console()


def _stream_question(
    api_url: str,
    query: str,
    thread_id: str,
    project_id: str | None = None,
    doc_type: str | None = None,
    max_retries: int = 2,
) -> None:
    """Consume POST /v1/chat/stream SSE events and render progress, tokens, and citations."""
    payload: dict[str, object] = {
        "query": query,
        "thread_id": thread_id,
        "max_retries": max_retries,
    }
    if project_id:
        payload["project_id"] = project_id
    if doc_type:
        payload["doc_type_filter"] = doc_type

    with (
        httpx.Client(base_url=api_url, timeout=120.0) as client,
        client.stream("POST", "/v1/chat/stream", json=payload) as response,
    ):
        response.raise_for_status()
        current_event = "message"
        answer_started = False

        for raw_line in response.iter_lines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("event:"):
                current_event = line.removeprefix("event:").strip()
                continue
            if not line.startswith("data:"):
                continue

            data_str = line.removeprefix("data:").strip()
            try:
                data = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if current_event == "status":
                console.print(f"[dim]• [{data.get('node')}] {data.get('detail', '')}[/dim]")
            elif current_event == "retrieval":
                sources = ", ".join(data.get("sources", []))
                console.print(
                    f"[dim]• [retrieval] {data.get('chunks_found', 0)} chunks ({sources})[/dim]"
                )
            elif current_event == "token":
                if not answer_started:
                    console.print("\n[bold cyan]Answer:[/bold cyan]")
                    answer_started = True
                console.print(data.get("delta", ""), end="", soft_wrap=True)
            elif current_event == "citations":
                console.print("\n\n[bold green]Citations:[/bold green]")
                for citation in data.get("citations", []):
                    section = citation.get("section_header") or "Document"
                    console.print(f"  - [green]{citation.get('source_file')}[/green] § {section}")
            elif current_event == "done":
                metrics = data.get("metrics", {})
                console.print(
                    f"\n[dim]Status: {data.get('status')} | "
                    f"Grounded: {data.get('groundedness_passed')} | "
                    f"Latency: {metrics.get('latency_ms', 0):.1f}ms | "
                    f"Cost: ${metrics.get('total_cost_usd', 0.0):.5f}[/dim]"
                )
            elif current_event == "error":
                console.print(
                    f"\n[bold red]Error ({data.get('code')}):[/bold red] {data.get('message')}"
                )


@app.command()
def health(
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Check API, PostgreSQL, and pgvector readiness."""
    with httpx.Client(base_url=api_url, timeout=10.0) as client:
        resp = client.get("/health")
        resp.raise_for_status()
        console.print_json(data=resp.json())


@app.command()
def projects(
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """List all indexed project namespaces."""
    with httpx.Client(base_url=api_url, timeout=10.0) as client:
        resp = client.get("/v1/projects")
        resp.raise_for_status()
        console.print_json(data=resp.json())


@app.command()
def ingest(
    directory: str = typer.Argument("sample_docs", help="Directory containing technical docs."),
    project: str = typer.Option(
        "default", "--project", "-p", help="Project namespace (e.g., blokheads)."
    ),
    force: bool = typer.Option(False, "--force", help="Re-embed all files even if unchanged."),
    prune: bool = typer.Option(False, "--prune", help="Delete chunks for files removed from disk."),
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Trigger incremental or full document ingestion for a project namespace."""
    with httpx.Client(base_url=api_url, timeout=120.0) as client:
        resp = client.post(
            "/v1/ingest",
            json={
                "project_id": project,
                "directory_path": directory,
                "force_reindex": force,
                "prune_deleted": prune,
            },
        )
        resp.raise_for_status()
        console.print_json(data=resp.json())


@app.command()
def update(
    file_path: str = typer.Argument(..., help="Path to a single doc file to update."),
    project: str = typer.Option(
        "default", "--project", "-p", help="Project namespace (e.g., blokheads)."
    ),
    base_dir: str | None = typer.Option(
        None, "--base-dir", help="Docs root directory for relative source_file keys."
    ),
    force: bool = typer.Option(False, "--force", help="Re-embed even if unchanged."),
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Incrementally update (or delete if removed) a single technical document."""
    with httpx.Client(base_url=api_url, timeout=120.0) as client:
        resp = client.post(
            "/v1/documents/update",
            json={
                "project_id": project,
                "file_path": file_path,
                "base_dir": base_dir,
                "force": force,
            },
        )
        resp.raise_for_status()
        console.print_json(data=resp.json())


@app.command()
def watch(
    directory: str = typer.Argument(..., help="Docs directory to watch for live updates."),
    project: str = typer.Option(
        "default", "--project", "-p", help="Project namespace (e.g., blokheads)."
    ),
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Watch a docs folder and sync modified or deleted files to DocGraph in real time."""
    from pathlib import Path

    from watchfiles import watch as watch_fs

    root = Path(directory).resolve()
    console.print(
        f"[bold cyan]Watching[/bold cyan] {root} for project [green]{project}[/green] "
        f"(Ctrl+C to stop)..."
    )
    allowed = {".md", ".markdown", ".yaml", ".yml", ".json"}
    with httpx.Client(base_url=api_url, timeout=120.0) as client:
        for changes in watch_fs(root):
            changed_paths = sorted(
                {Path(p) for _, p in changes if Path(p).suffix.lower() in allowed}
            )
            for path in changed_paths:
                try:
                    resp = client.post(
                        "/v1/documents/update",
                        json={
                            "project_id": project,
                            "file_path": str(path),
                            "base_dir": str(root),
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    console.print(
                        f"[dim]• {data['action']}: {data['source_file']} "
                        f"(indexed={data['chunks_indexed']}, deleted={data['chunks_deleted']})[/dim]"
                    )
                except Exception as exc:
                    console.print(f"[red]• failed to sync {path}: {exc}[/red]")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Technical question to ask DocGraph."),
    project: str | None = typer.Option(
        None, "--project", "-p", help="Restrict retrieval to a specific project namespace."
    ),
    thread_id: str | None = typer.Option(None, help="Optional LangGraph thread ID."),
    doc_type: str | None = typer.Option(None, help="Optional filter: markdown|openapi|adr|runbook"),
    max_retries: int = typer.Option(2, help="Maximum CRAG retrieval retries."),
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Ask a single question using SSE streaming."""
    effective_thread = thread_id or f"cli_{uuid.uuid4().hex[:10]}"
    _stream_question(
        api_url=api_url,
        query=question,
        thread_id=effective_thread,
        project_id=project,
        doc_type=doc_type,
        max_retries=max_retries,
    )


@app.command()
def chat(
    project: str | None = typer.Option(
        None, "--project", "-p", help="Restrict retrieval to a specific project namespace."
    ),
    thread_id: str | None = typer.Option(None, help="Optional thread ID to resume."),
    api_url: str = typer.Option("http://localhost:8000", help="Base URL of the FastAPI server."),
) -> None:
    """Start an interactive multi-turn SSE chat session."""
    effective_thread = thread_id or f"cli_{uuid.uuid4().hex[:10]}"
    scope_label = project or "all projects"
    console.print(
        Panel(
            f"Connected to {api_url}\nProject: {scope_label}\n"
            f"Thread ID: {effective_thread}\nType 'exit' or 'quit' to end.",
            title="DocGraph CLI",
        )
    )
    while True:
        try:
            question = console.input("\n[bold yellow]You>[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break
        _stream_question(
            api_url=api_url,
            query=question,
            thread_id=effective_thread,
            project_id=project,
        )


if __name__ == "__main__":
    app()
