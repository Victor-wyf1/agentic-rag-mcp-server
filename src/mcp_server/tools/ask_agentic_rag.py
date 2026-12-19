"""MCP Tool: ask_agentic_rag

Exposes the controllable 6-node LangGraph Agentic RAG engine via MCP protocol.
Supports multi-document query decomposition (Send fan-out), CRAG two-tier
evidence sufficiency grading with bounded corrective retrieval (max_rounds<=3),
indirect prompt-injection quarantine, and deterministic physical-page citation
verification.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any, Dict, Optional

from mcp import types

from src.agentic_rag.orchestrator import AgenticRAGOrchestrator
from src.core.settings import Settings, load_settings

logger = logging.getLogger(__name__)

TOOL_NAME = "ask_agentic_rag"
TOOL_DESCRIPTION = """Answer complex, cross-document, or version-sensitive questions using the controllable Agentic RAG state machine.

Unlike single-shot chunk retrieval (`query_knowledge_hub`), this tool:
1. Decomposes multi-entity comparisons & relational joins into parallel sub-queries
2. Expands ±1 adjacent physical pages with exact page provenance preserved
3. Evaluates evidence sufficiency & version/errata conflicts (bounded CRAG loop, max_rounds<=3)
4. Quarantines indirect prompt injections inside retrieved documents
5. Returns a citation-verified answer with deterministically checked PDF filenames, physical page numbers, and honest abstention when evidence is missing
"""

TOOL_INPUT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "The user question (single-hop, cross-document comparison, version/rule check, etc.).",
        },
        "collection": {
            "type": "string",
            "description": "Target knowledge base collection name.",
        },
        "path": {
            "type": "string",
            "description": "Optional PDF file path or directory path scope.",
        },
        "max_rounds": {
            "type": "integer",
            "description": "Maximum corrective retrieval rounds (1 to 3, default: 2).",
            "default": 2,
            "minimum": 1,
            "maximum": 3,
        },
    },
    "required": ["query"],
}

_orchestrator_instance: Optional[AgenticRAGOrchestrator] = None


def get_orchestrator_instance(settings: Optional[Settings] = None) -> AgenticRAGOrchestrator:
    global _orchestrator_instance
    if _orchestrator_instance is None:
        _orchestrator_instance = AgenticRAGOrchestrator(settings=settings or load_settings())
    return _orchestrator_instance


async def ask_agentic_rag_handler(
    query: str,
    collection: Optional[str] = None,
    path: Optional[str] = None,
    max_rounds: int = 2,
) -> types.CallToolResult:
    """MCP handler for ask_agentic_rag."""
    if not query or not query.strip():
        return types.CallToolResult(
            content=[types.TextContent(type="text", text="参数错误: query 不能为空")],
            isError=True,
        )

    try:
        orchestrator = get_orchestrator_instance()
        response = await asyncio.to_thread(
            orchestrator.ask,
            query=query,
            collection=collection,
            path=path,
            max_rounds=max_rounds,
        )
        structured_meta = {
            "route": response.route,
            "abstained": response.abstained,
            "retrieval_rounds": response.retrieval_rounds,
            "sub_queries_executed": response.sub_queries_executed,
            "total_evidence_chunks": response.total_evidence_chunks,
            "citations": [c.model_dump() for c in response.citations],
            "invalid_citations_removed": response.invalid_citations_removed,
            "security_audit": response.security_audit,
            "total_elapsed_ms": response.total_elapsed_ms,
            "usage_tokens": response.usage_tokens,
            "trace_id": response.trace_id,
        }
        return types.CallToolResult(
            content=[
                types.TextContent(type="text", text=response.answer),
                types.TextContent(
                    type="text",
                    text=(
                        "\n---\n**Agentic RAG Metadata (JSON):**\n```json\n"
                        f"{json.dumps(structured_meta, ensure_ascii=False, indent=2)}\n```"
                    ),
                ),
            ],
            isError=False,
        )
    except ValueError as exc:
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"参数错误: {exc}")],
            isError=True,
        )
    except Exception as exc:
        logger.exception("ask_agentic_rag failed: %s", exc)
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=f"Agentic RAG 执行异常: {exc}")],
            isError=True,
        )


def register_tool(protocol_handler: Any) -> None:
    """Register ask_agentic_rag with the MCP ProtocolHandler."""
    protocol_handler.register_tool(
        name=TOOL_NAME,
        description=TOOL_DESCRIPTION,
        input_schema=TOOL_INPUT_SCHEMA,
        handler=ask_agentic_rag_handler,
    )
    logger.info("Registered MCP tool: %s", TOOL_NAME)
