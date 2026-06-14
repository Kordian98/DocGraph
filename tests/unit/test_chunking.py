"""Unit tests for structure-aware Markdown and OpenAPI chunkers."""

from pathlib import Path

from agentic_rag.ingestion.chunkers.markdown import chunk_markdown_document
from agentic_rag.ingestion.chunkers.openapi import chunk_openapi_document, is_openapi_document


def test_markdown_chunker_never_splits_code_blocks_or_tables() -> None:
    doc = """# Webhooks

## Verification

Introductory text before code.

```python
def verify(a: bytes, b: bytes) -> bool:
    line_1 = "keep intact"
    line_2 = "never split mid-snippet"
    return a == b
```

## Error Codes

| Code | Status | Action |
| :--- | :--- | :--- |
| ERR_4091 | 409 | Update endpoint |
| ERR_4092 | 423 | Unquarantine endpoint |
| ERR_4095 | 400 | Enforce HTTPS TLS 1.2+ |
"""
    chunks = chunk_markdown_document(doc, source_file="docs/webhooks.md", max_chars=240)
    assert len(chunks) >= 2

    code_chunks = [c for c in chunks if c.metadata.contains_code]
    assert len(code_chunks) == 1
    assert "```python" in code_chunks[0].content
    assert "return a == b\n```" in code_chunks[0].content

    table_chunks = [c for c in chunks if c.metadata.contains_table]
    assert len(table_chunks) == 1
    assert "ERR_4091" in table_chunks[0].content
    assert "ERR_4092" in table_chunks[0].content
    assert "ERR_4095" in table_chunks[0].content


def test_markdown_chunker_detects_adr_and_runbook_types() -> None:
    adr_path = Path("sample_docs/adrs/ADR-001-idempotency-keys.md")
    adr_chunks = chunk_markdown_document(
        adr_path.read_text(encoding="utf-8"),
        source_file="adrs/ADR-001-idempotency-keys.md",
    )
    assert adr_chunks
    assert all(c.metadata.doc_type == "adr" for c in adr_chunks)
    assert all(c.metadata.adr_id == "ADR-001" for c in adr_chunks)

    runbook_path = Path("sample_docs/runbooks/webhook-delivery-lag.md")
    rb_chunks = chunk_markdown_document(
        runbook_path.read_text(encoding="utf-8"),
        source_file="runbooks/webhook-delivery-lag.md",
    )
    assert rb_chunks
    assert all(c.metadata.doc_type == "runbook" for c in rb_chunks)


def test_openapi_chunker_creates_one_schema_complete_chunk_per_operation() -> None:
    spec_path = Path("sample_docs/openapi/paypulse_v2.yaml")
    raw = spec_path.read_text(encoding="utf-8")
    assert is_openapi_document(raw, "openapi/paypulse_v2.yaml")

    chunks = chunk_openapi_document(raw, source_file="openapi/paypulse_v2.yaml")
    assert len(chunks) == 3

    endpoints = {(c.metadata.http_method, c.metadata.endpoint_path) for c in chunks}
    assert ("POST", "/v2/webhooks") in endpoints
    assert ("POST", "/v2/payouts") in endpoints
    assert ("GET", "/v2/events/{event_id}") in endpoints

    payout_chunk = next(c for c in chunks if c.metadata.endpoint_path == "/v2/payouts")
    # $ref to CreatePayoutRequest must be expanded inline so schema is never fragmented
    assert "amount_minor" in payout_chunk.content
    assert "USD" in payout_chunk.content
    assert payout_chunk.metadata.operation_id == "createPayout"
    assert payout_chunk.metadata.doc_type == "openapi"
