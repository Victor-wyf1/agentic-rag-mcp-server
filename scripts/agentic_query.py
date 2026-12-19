#!/usr/bin/env python
"""CLI for running the controllable 6-node LangGraph Agentic RAG engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.agentic_rag.orchestrator import AgenticRAGOrchestrator
from src.core.settings import load_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controllable LangGraph Agentic RAG query with citation verification."
    )
    parser.add_argument("--query", "-q", required=True, help="Question to answer.")
    parser.add_argument("--collection", "-c", default=None, help="Collection name.")
    parser.add_argument("--path", default=None, help="Optional PDF file or directory scope.")
    parser.add_argument("--max-rounds", type=int, default=2, help="Max retrieval rounds (1-3).")
    parser.add_argument("--config", default=None, help="Optional path to settings.yaml.")
    parser.add_argument("--json", action="store_true", help="Output full JSON response.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = load_settings(args.config)
    orchestrator = AgenticRAGOrchestrator(settings=settings)
    response = orchestrator.ask(
        query=args.query,
        collection=args.collection,
        path=args.path,
        max_rounds=args.max_rounds,
    )
    if args.json:
        print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))
    else:
        print("=" * 68)
        print(
            f"[Agentic RAG] route={response.route} | rounds={response.retrieval_rounds} | "
            f"sub_queries={len(response.sub_queries_executed)} | evidence={response.total_evidence_chunks} | "
            f"abstained={response.abstained} | latency={response.total_elapsed_ms:.0f}ms"
        )
        print("=" * 68)
        print(response.answer)
        print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
