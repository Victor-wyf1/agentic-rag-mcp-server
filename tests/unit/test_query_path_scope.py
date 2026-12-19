"""Tests for CLI and MCP query path-scope inputs."""

import asyncio
import sys
from pathlib import Path

from src.core.response.response_builder import MCPToolResponse
from src.core.trace import TraceCollector
from src.mcp_server.tools.query_knowledge_hub import (
    QueryKnowledgeHubConfig,
    QueryKnowledgeHubTool,
    TOOL_INPUT_SCHEMA,
)


def test_cli_accepts_path_argument(monkeypatch, tmp_path: Path) -> None:
    from scripts.query import parse_args

    pdf_path = tmp_path / "guide.pdf"
    pdf_path.touch()
    monkeypatch.setattr(
        sys,
        "argv",
        ["query.py", "--query", "question", "--path", str(pdf_path)],
    )

    assert parse_args().path == str(pdf_path)


def test_mcp_path_is_optional_string_parameter() -> None:
    assert TOOL_INPUT_SCHEMA["properties"]["path"]["type"] == "string"
    assert TOOL_INPUT_SCHEMA["required"] == ["query"]


def test_mcp_execute_scopes_search_to_selected_pdf(monkeypatch, tmp_path: Path) -> None:
    class CapturingHybridSearch:
        filters = None

        def search(self, **kwargs):
            self.filters = kwargs["filters"]
            return []

    pdf_path = tmp_path / "guide.pdf"
    pdf_path.touch()
    hybrid = CapturingHybridSearch()
    tool = QueryKnowledgeHubTool(
        config=QueryKnowledgeHubConfig(enable_rerank=False),
        hybrid_search=hybrid,
    )
    monkeypatch.setattr(tool, "_ensure_initialized", lambda collection: None)
    monkeypatch.setattr(TraceCollector, "collect", lambda self, trace: None)

    asyncio.run(tool.execute(query="question", path=str(pdf_path)))

    assert hybrid.filters == {"source_path": {"$in": [str(pdf_path.resolve())]}}


def test_empty_mcp_folder_does_not_run_search(monkeypatch, tmp_path: Path) -> None:
    class CapturingHybridSearch:
        called = False

        def search(self, **kwargs):
            self.called = True
            return []

    hybrid = CapturingHybridSearch()
    tool = QueryKnowledgeHubTool(
        config=QueryKnowledgeHubConfig(enable_rerank=False),
        hybrid_search=hybrid,
    )
    monkeypatch.setattr(tool, "_ensure_initialized", lambda collection: None)
    monkeypatch.setattr(TraceCollector, "collect", lambda self, trace: None)

    asyncio.run(tool.execute(query="question", path=str(tmp_path)))

    assert not hybrid.called