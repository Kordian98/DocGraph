"""Document ingestion, project namespace, and index management endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query

from agentic_rag.api.dependencies import AppContainer, get_container
from agentic_rag.schemas.api import (
    DeleteDocumentResponse,
    DocumentListResponse,
    IngestRequest,
    IngestResponse,
    ProjectListResponse,
    UpdateDocumentRequest,
    UpdateDocumentResponse,
)
from agentic_rag.schemas.documents import DocumentType

router = APIRouter(prefix="/v1", tags=["Ingestion"])


@router.post("/ingest", response_model=IngestResponse, summary="Ingest technical documentation")
async def ingest_documents(
    payload: IngestRequest,
    container: AppContainer = Depends(get_container),
) -> IngestResponse:
    """Deterministically chunk, embed, deduplicate, and index docs scoped to project_id."""
    try:
        return await container.ingestion_pipeline.ingest_directory(
            directory_path=payload.directory_path,
            force_reindex=payload.force_reindex,
            project_id=payload.project_id,
            prune_deleted=payload.prune_deleted,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/documents/update",
    response_model=UpdateDocumentResponse,
    summary="Incrementally update a single document",
)
async def update_single_document(
    payload: UpdateDocumentRequest,
    container: AppContainer = Depends(get_container),
) -> UpdateDocumentResponse:
    """Re-index or delete a single file inside project_id without touching unchanged files."""
    return await container.ingestion_pipeline.update_document(
        file_path=payload.file_path,
        project_id=payload.project_id,
        base_dir=payload.base_dir,
        force=payload.force,
    )


@router.get("/projects", response_model=ProjectListResponse, summary="List indexed projects")
async def list_projects(
    container: AppContainer = Depends(get_container),
) -> ProjectListResponse:
    """List all indexed project namespaces with file and chunk counts."""
    projects = await container.repository.list_projects()
    return ProjectListResponse(total_projects=len(projects), projects=projects)


@router.delete(
    "/projects/{project_id}",
    response_model=DeleteDocumentResponse,
    summary="Delete all indexed chunks for a project",
)
async def delete_project(
    project_id: str,
    container: AppContainer = Depends(get_container),
) -> DeleteDocumentResponse:
    """Delete all indexed chunks belonging to the given project namespace."""
    deleted = await container.repository.delete_project(project_id)
    if deleted == 0:
        raise HTTPException(
            status_code=404, detail=f"No indexed chunks found for project '{project_id}'."
        )
    return DeleteDocumentResponse(project_id=project_id, source_file="*", deleted_chunks=deleted)


@router.get("/documents", response_model=DocumentListResponse, summary="List indexed documents")
async def list_documents(
    project_id: str | None = Query(default=None),
    doc_type: DocumentType | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> DocumentListResponse:
    """List indexed files filtered optionally by project_id and/or doc_type."""
    docs = await container.repository.list_documents(doc_type=doc_type, project_id=project_id)
    return DocumentListResponse(
        total_files=len(docs),
        total_chunks=sum(d.chunk_count for d in docs),
        documents=docs,
    )


@router.delete(
    "/documents/{source_file:path}",
    response_model=DeleteDocumentResponse,
    summary="Delete indexed chunks for a source file",
)
async def delete_document(
    source_file: str,
    project_id: str = Query(default="default"),
    container: AppContainer = Depends(get_container),
) -> DeleteDocumentResponse:
    """Delete all indexed chunks originating from source_file inside project_id."""
    deleted = await container.repository.delete_by_source_file(
        source_file,
        project_id=project_id,
    )
    if deleted == 0:
        raise HTTPException(
            status_code=404,
            detail=f"No indexed chunks found for '{source_file}' in project '{project_id}'.",
        )
    return DeleteDocumentResponse(
        project_id=project_id,
        source_file=source_file,
        deleted_chunks=deleted,
    )
