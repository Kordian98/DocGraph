"""FastMCP server exposing Agentic RAG tools to Claude Code and Cursor."""

from agentic_rag.mcp.server import create_mcp_server, main

__all__ = ["create_mcp_server", "main"]
