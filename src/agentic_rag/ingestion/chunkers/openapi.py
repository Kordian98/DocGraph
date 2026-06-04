"""Structure-aware OpenAPI 3.x (YAML/JSON) chunker.

Produces one self-contained chunk per (path, HTTP method) operation with local
$ref component schemas inlined so endpoint schemas are never truncated mid-definition.
"""

import json
from typing import Any

import yaml

from agentic_rag.schemas.documents import ChunkMetadata, DocumentChunk

_HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")


def _resolve_local_refs(
    node: Any,
    root_spec: dict[str, Any],
    seen_refs: set[str] | None = None,
) -> Any:
    """Recursively expand internal JSON Pointer $ref definitions without cycles."""
    seen = set() if seen_refs is None else seen_refs

    if isinstance(node, dict):
        if "$ref" in node and isinstance(node["$ref"], str) and node["$ref"].startswith("#/"):
            ref = node["$ref"]
            if ref in seen:
                return {"$ref": ref}
            target: Any = root_spec
            for part in ref[2:].split("/"):
                if isinstance(target, dict) and part in target:
                    target = target[part]
                else:
                    return node
            return _resolve_local_refs(target, root_spec, seen | {ref})
        return {k: _resolve_local_refs(v, root_spec, seen) for k, v in node.items()}

    if isinstance(node, list):
        return [_resolve_local_refs(item, root_spec, seen) for item in node]

    return node


def is_openapi_document(raw_text: str, source_file: str) -> bool:
    """Detect whether a YAML or JSON document is an OpenAPI specification."""
    lower = source_file.lower()
    if not (lower.endswith(".yaml") or lower.endswith(".yml") or lower.endswith(".json")):
        return False
    try:
        parsed = json.loads(raw_text) if lower.endswith(".json") else yaml.safe_load(raw_text)
    except Exception:
        return False
    return (
        isinstance(parsed, dict)
        and ("openapi" in parsed or "swagger" in parsed)
        and "paths" in parsed
    )


def chunk_openapi_document(
    content: str,
    source_file: str,
    project_id: str = "default",
) -> list[DocumentChunk]:
    """Split an OpenAPI YAML/JSON spec into per-operation, schema-complete chunks."""
    lower = source_file.lower()
    spec: dict[str, Any] = (
        json.loads(content) if lower.endswith(".json") else yaml.safe_load(content)
    )
    if not isinstance(spec, dict):
        return []

    info = spec.get("info", {})
    api_title = info.get("title", "OpenAPI Spec")
    api_version = info.get("version", "")
    servers = [s.get("url", "") for s in spec.get("servers", []) if isinstance(s, dict)]

    paths = spec.get("paths", {})
    if not isinstance(paths, dict):
        return []

    chunks: list[DocumentChunk] = []
    chunk_index = 0

    for endpoint_path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        shared_params = path_item.get("parameters", [])

        for method in _HTTP_METHODS:
            operation = path_item.get(method)
            if not isinstance(operation, dict):
                continue

            http_method = method.upper()
            operation_id = operation.get("operationId")
            summary = operation.get("summary", "")
            description = operation.get("description", "")
            section_header = (
                f"{http_method} {endpoint_path}: {summary}"
                if summary
                else f"{http_method} {endpoint_path}"
            )

            resolved_params = _resolve_local_refs(
                [*shared_params, *operation.get("parameters", [])],
                spec,
            )
            resolved_body = _resolve_local_refs(operation.get("requestBody"), spec)
            resolved_responses = _resolve_local_refs(operation.get("responses", {}), spec)
            security = operation.get("security", spec.get("security"))

            doc_payload: dict[str, Any] = {
                "api": f"{api_title} {api_version}".strip(),
                "servers": servers,
                "endpoint": f"{http_method} {endpoint_path}",
                "operationId": operation_id,
                "summary": summary,
                "description": description,
            }
            if security:
                doc_payload["security"] = security
            if resolved_params:
                doc_payload["parameters"] = resolved_params
            if resolved_body:
                doc_payload["requestBody"] = resolved_body
            if resolved_responses:
                doc_payload["responses"] = resolved_responses

            rendered_yaml = yaml.safe_dump(doc_payload, sort_keys=False, width=100)
            chunk_text = (
                f"[{source_file} | {section_header}]\n"
                f"Endpoint: {http_method} {endpoint_path}\n"
                f"```yaml\n{rendered_yaml.strip()}\n```"
            )

            metadata = ChunkMetadata(
                project_id=project_id,
                source_file=source_file,
                doc_type="openapi",
                section_header=section_header,
                endpoint_path=endpoint_path,
                http_method=http_method,
                operation_id=operation_id,
                chunk_index=chunk_index,
                contains_code=True,
                contains_table=False,
            )
            chunks.append(DocumentChunk.create(content=chunk_text, metadata=metadata))
            chunk_index += 1

    return chunks
