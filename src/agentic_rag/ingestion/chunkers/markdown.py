"""Structure-aware Markdown, ADR, and runbook chunker.

Splits documents along Markdown heading hierarchies while guaranteeing that fenced
code blocks and Markdown tables are never split in the middle.
"""

import re
from dataclasses import dataclass

from agentic_rag.schemas.documents import ChunkMetadata, DocumentChunk, DocumentType

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_TABLE_LINE_RE = re.compile(r"^\s*\|.*\|\s*$")
_ADR_ID_RE = re.compile(r"\b(ADR-\d{3,4})\b", re.IGNORECASE)


@dataclass
class _AtomicBlock:
    text: str
    is_code: bool = False
    is_table: bool = False


def infer_markdown_doc_type(source_file: str, content: str) -> tuple[DocumentType, str | None]:
    """Infer whether a Markdown file is an ADR, runbook, or general technical doc."""
    lowered_path = source_file.lower()
    adr_match = _ADR_ID_RE.search(source_file) or _ADR_ID_RE.search(content[:400])
    if "adr" in lowered_path.split("/") or (
        adr_match and ("# adr" in content[:200].lower() or "adrs/" in lowered_path)
    ):
        return "adr", adr_match.group(1).upper() if adr_match else None
    if "runbook" in lowered_path or content.lstrip().lower().startswith("# runbook"):
        return "runbook", None
    return "markdown", None


def _split_into_atomic_blocks(section_lines: list[str]) -> list[_AtomicBlock]:
    """Parse lines inside a section into indivisible blocks (code, tables, paragraphs)."""
    blocks: list[_AtomicBlock] = []
    i = 0
    n = len(section_lines)

    while i < n:
        line = section_lines[i]
        if not line.strip():
            i += 1
            continue

        # 1. Fenced code block (keep completely intact)
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            fence_marker = fence_match.group(1)
            code_lines = [line]
            i += 1
            while i < n:
                code_lines.append(section_lines[i])
                if section_lines[i].lstrip().startswith(fence_marker):
                    i += 1
                    break
                i += 1
            blocks.append(_AtomicBlock(text="\n".join(code_lines).strip(), is_code=True))
            continue

        # 2. Markdown table (keep header, separator, and all rows intact)
        if _TABLE_LINE_RE.match(line):
            table_lines = [line]
            i += 1
            while i < n and _TABLE_LINE_RE.match(section_lines[i]):
                table_lines.append(section_lines[i])
                i += 1
            blocks.append(_AtomicBlock(text="\n".join(table_lines).strip(), is_table=True))
            continue

        # 3. Paragraph / list block until blank line, fence, or table
        para_lines = [line]
        i += 1
        while i < n:
            nxt = section_lines[i]
            if not nxt.strip() or _FENCE_RE.match(nxt) or _TABLE_LINE_RE.match(nxt):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append(_AtomicBlock(text="\n".join(para_lines).strip()))

    return blocks


def chunk_markdown_document(
    content: str,
    source_file: str,
    max_chars: int = 1800,
    project_id: str = "default",
) -> list[DocumentChunk]:
    """Chunk Markdown/ADR/runbook text without splitting code blocks or tables."""
    doc_type, adr_id = infer_markdown_doc_type(source_file, content)
    lines = content.splitlines()

    sections: list[tuple[str, list[str]]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    in_code_fence = False
    fence_marker = ""

    def flush_section() -> None:
        if any(line.strip() for line in current_lines):
            header_path = " > ".join(title for _, title in heading_stack) or source_file
            sections.append((header_path, list(current_lines)))

    for line in lines:
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_code_fence:
                in_code_fence = True
                fence_marker = marker
            elif line.lstrip().startswith(fence_marker):
                in_code_fence = False
                fence_marker = ""
            current_lines.append(line)
            continue

        heading_match = None if in_code_fence else _HEADING_RE.match(line)
        if heading_match:
            flush_section()
            current_lines = []
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
        else:
            current_lines.append(line)

    flush_section()

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for section_header, section_lines in sections:
        blocks = _split_into_atomic_blocks(section_lines)
        if not blocks:
            continue

        header_prefix = f"[{source_file} | {section_header}]\n"
        buffer: list[_AtomicBlock] = []
        buffer_len = len(header_prefix)

        def emit_buffer(
            items: list[_AtomicBlock],
            prefix: str,
            header: str,
        ) -> None:
            nonlocal chunk_index
            if not items:
                return
            body = prefix + "\n\n".join(b.text for b in items)
            metadata = ChunkMetadata(
                project_id=project_id,
                source_file=source_file,
                doc_type=doc_type,
                section_header=header,
                adr_id=adr_id,
                chunk_index=chunk_index,
                contains_code=any(b.is_code for b in items),
                contains_table=any(b.is_table for b in items),
            )
            chunks.append(DocumentChunk.create(content=body, metadata=metadata))
            chunk_index += 1

        for block in blocks:
            addition_len = len(block.text) + 2
            if buffer and buffer_len + addition_len > max_chars:
                emit_buffer(buffer, header_prefix, section_header)
                buffer = []
                buffer_len = len(header_prefix)
            buffer.append(block)
            buffer_len += addition_len

        emit_buffer(buffer, header_prefix, section_header)

    return chunks
