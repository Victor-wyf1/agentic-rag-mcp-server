#!/usr/bin/env python
"""Query script for the Modular RAG MCP Server.

This script provides a command-line interface for querying the knowledge hub
using HybridSearch (Dense + Sparse + RRF) with optional reranking.

Usage:
    # Run a single query
    python scripts/query.py --query "Azure OpenAI 配置步骤" --collection technical_docs

    # Verbose mode (show dense/sparse/fusion/rerank results)
    python scripts/query.py --query "RRF 是什么" --verbose

    # Disable reranking
    python scripts/query.py --query "RRF 是什么" --no-rerank

Exit codes:
    0 - Success
    1 - Query failure
    2 - Configuration error
"""

import argparse
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# Ensure project root is on sys.path
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

# Set UTF-8 encoding for Windows console
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

# Ensure project root is in path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.core.settings import load_settings
from src.core.query_engine.pipeline_factory import (
    build_retrieval_pipeline,
    generate_grounded_answer,
)
from src.core.query_engine.source_scope import resolve_source_paths
from src.core.trace import TraceContext, TraceCollector
from src.ingestion.storage.image_storage import ImageStorage
from src.libs.llm import LLMFactory
from src.observability.logger import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Query documents from the Modular RAG knowledge hub.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--query", "-q",
        required=True,
        help="Query string."
    )

    parser.add_argument(
        "--collection", "-c",
        default="default",
        help="Collection name (default: 'default')"
    )

    parser.add_argument(
        "--path",
        help="Restrict search to one PDF file or all PDFs under a directory (recursive)."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Max number of results (default: 10)"
    )

    parser.add_argument(
        "--config",
        default=str(_REPO_ROOT / "config" / "settings.yaml"),
        help="Path to configuration file (default: config/settings.yaml)"
    )

    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable reranking even if enabled in settings"
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print intermediate results (dense/sparse/fusion/rerank)"
    )

    parser.add_argument(
        "--answer",
        action="store_true",
        help="Generate a natural-language answer from the retrieved chunks."
    )

    parser.add_argument(
        "--expand-context",
        action="store_true",
        help="Expand top hits with adjacent chunks/pages from the same PDF (provenance preserved)."
    )

    return parser.parse_args()


def _format_filters(filters: Dict[str, Any]) -> str:
    if not filters:
        return "(none)"
    return ", ".join(f"{k}={v}" for k, v in filters.items())


def _print_results(results: List[Any], top_k: int, title: str = "RESULTS") -> None:
    print("\n" + "=" * 60)
    print(f"{title} (top_k={top_k}, returned={len(results)})")
    print("=" * 60)

    for idx, result in enumerate(results, start=1):
        metadata = result.metadata or {}
        source_path = metadata.get("source_path", "")
        chunk_index = metadata.get("chunk_index", "")
        page_num = metadata.get("page_num", "")
        snippet = (result.text or "").replace("\n", " ")[:200]

        print(f"#{idx:02d}  score={result.score:.4f}  id={result.chunk_id}")
        print(f"     source_path={source_path}")
        if chunk_index != "":
            print(f"     chunk_index={chunk_index}")
        if page_num != "":
            print(f"     page_num={page_num}")
        print(f"     text={snippet}...")

    print("=" * 60)


def _build_components(settings, collection: str):
    bundle = build_retrieval_pipeline(settings=settings, collection=collection)
    return bundle.hybrid_search, bundle.reranker, bundle.context_expander


def _generate_answer(
    settings,
    query: str,
    results: List[Any],
    trace: Optional[TraceContext] = None,
    on_token: Optional[Callable[[str], None]] = None,
) -> str:
    """Generate a grounded natural-language answer from retrieved chunks."""
    llm = LLMFactory.create(settings)
    if getattr(llm, "supports_streaming", False):
        generation_started = time.perf_counter()
        first_token_recorded = False
        answer_parts: List[str] = []

        def _capture(tok: str) -> None:
            nonlocal first_token_recorded
            if not first_token_recorded:
                if trace is not None:
                    trace.metadata["first_token_latency_ms"] = round(
                        (time.perf_counter() - generation_started) * 1000.0,
                        2,
                    )
                first_token_recorded = True
            answer_parts.append(tok)
            if on_token is not None:
                on_token(tok)

        return generate_grounded_answer(
            settings=settings,
            query=query,
            results=results,
            trace=None,  # record TTFT deterministically via _capture
            on_token=_capture,
            llm=llm,
        )

    return generate_grounded_answer(
        settings=settings,
        query=query,
        results=results,
        trace=trace,
        llm=llm,
    )


def _print_source_image_references(results: List[Any], collection: str) -> None:
    """Print image file mappings using the same source numbers as the answer."""
    source_images = []
    for source_number, result in enumerate(results[:5], start=1):
        image_ids = re.findall(r"\[IMAGE:\s*([^\]]+)\]", result.text or "")
        source_images.extend(
            (source_number, image_id.strip())
            for image_id in dict.fromkeys(image_ids)
        )

    if not source_images:
        return

    print("\nSOURCE IMAGE REFERENCES")
    try:
        storage = ImageStorage(
            db_path=str(_REPO_ROOT / "data" / "db" / "image_index.db"),
            images_root=str(_REPO_ROOT / "data" / "images"),
        )
        try:
            images_by_id = {
                image["image_id"]: image
                for image in storage.list_images(collection=collection)
            }
        finally:
            storage.close()
    except Exception as e:
        print(f"[WARN] Could not load image index: {e}")
        images_by_id = {}

    for source_number, image_id in source_images:
        image = images_by_id.get(image_id)
        if not image:
            print(f"[Source {source_number}] image_id={image_id} (image file not indexed)")
            continue

        image_path = image["file_path"]
        page_num = image.get("page_num")
        page_text = f", page {page_num}" if page_num is not None else ""
        print(f"[Source {source_number}] image_id={image_id}{page_text}")
        print(f"     file={image_path}")
        print(f"     view: open {shlex.quote(image_path)}")


def _run_query(
    hybrid_search,
    reranker,
    query: str,
    top_k: Optional[int],
    use_rerank: bool,
    verbose: bool,
    answer: bool,
    settings: Any,
    source_paths: Optional[List[str]] = None,
    collection: str = "default",
    context_expander: Any = None,
    expand_context: bool = False,
) -> int:
    trace = TraceContext(trace_type="query")
    trace.metadata["query"] = query[:200]
    trace.metadata["top_k"] = top_k
    trace.metadata["source"] = "cli"
    trace.metadata["collection"] = collection

    if source_paths == []:
        print("[INFO] 指定范围内没有找到 PDF 文件。")
        return 0

    try:
        hybrid_result = hybrid_search.search(
            query=query,
            top_k=top_k,
            filters=(
                {"source_path": {"$in": source_paths}}
                if source_paths is not None
                else None
            ),
            trace=trace,
            return_details=verbose,
        )
    except Exception as e:
        print(f"[FAIL] Hybrid search failed: {e}")
        TraceCollector().collect(trace)
        return 1

    if verbose:
        results = hybrid_result.results
        if hybrid_result.used_fallback:
            print(
                f"[WARN] HybridSearch fallback used. "
                f"dense_error={hybrid_result.dense_error}, "
                f"sparse_error={hybrid_result.sparse_error}"
            )
        if hybrid_result.processed_query:
            print(
                f"[INFO] ProcessedQuery keywords={hybrid_result.processed_query.keywords} "
                f"filters={_format_filters(hybrid_result.processed_query.filters)}"
            )
        _print_results(hybrid_result.dense_results or [], top_k=top_k, title="DENSE RESULTS")
        _print_results(hybrid_result.sparse_results or [], top_k=top_k, title="SPARSE RESULTS")
        _print_results(hybrid_result.results, top_k=top_k, title="FUSION RESULTS")
    else:
        results = hybrid_result

    effective_top_k = top_k if top_k is not None else len(results)

    if not results:
        print("[INFO] 未找到相关文档，请先运行 ingest.py 摄取数据。")
        return 0

    # Optional reranking
    if use_rerank and reranker.is_enabled:
        try:
            rerank_result = reranker.rerank(query=query, results=results, top_k=top_k, trace=trace)
            results = rerank_result.results
            if verbose and rerank_result.used_fallback:
                print(
                    f"[WARN] Rerank fallback used: {rerank_result.fallback_reason} "
                    f"(reranker={rerank_result.reranker_type})"
                )
            if verbose:
                _print_results(results, top_k=top_k, title="RERANK RESULTS")
        except Exception as e:
            print(f"[WARN] Reranking failed: {e}. Using original order.")
    elif verbose and not reranker.is_enabled:
        print("[INFO] Reranking disabled by settings.")

    if expand_context and context_expander is not None and results:
        results = context_expander.expand(results, max_total_results=(effective_top_k or 5) + 4)

    _print_results(results, top_k=effective_top_k)

    if answer:
        try:
            print("\n" + "=" * 60)
            print("NATURAL LANGUAGE ANSWER")
            print("=" * 60)
            streamed_tokens = []

            def _print_token(token: str) -> None:
                streamed_tokens.append(token)
                print(token, end="", flush=True)

            answer_text = _generate_answer(
                settings,
                query,
                results,
                trace=trace,
                on_token=_print_token,
            )
            if streamed_tokens:
                print()
            else:
                print(answer_text)
            _print_source_image_references(results, collection)
            print("=" * 60)
        except Exception as e:
            print(f"[WARN] Answer generation failed: {e}")

    TraceCollector().collect(trace)
    return 0


def main() -> int:
    args = parse_args()

    # Load configuration
    try:
        config_path = Path(args.config)
        if not config_path.exists():
            print(f"[FAIL] Configuration file not found: {config_path}")
            return 2
        settings = load_settings(str(config_path))
        print(f"[OK] Configuration loaded from: {config_path}")
    except Exception as e:
        print(f"[FAIL] Failed to load configuration: {e}")
        return 2

    try:
        source_paths = resolve_source_paths(args.path)
    except ValueError as e:
        print(f"[FAIL] Invalid source path: {e}")
        return 2

    print("[*] Modular RAG Query Script")
    print("=" * 60)
    print(f"Collection: {args.collection}")

    try:
        hybrid_search, reranker, context_expander = _build_components(settings, args.collection)
    except Exception as e:
        print(f"[FAIL] Failed to initialize query components: {e}")
        logger.exception("Query initialization failed")
        return 2

    use_rerank = not args.no_rerank

    # Single-query mode
    return _run_query(
        hybrid_search=hybrid_search,
        reranker=reranker,
        query=args.query,
        top_k=args.top_k,
        use_rerank=use_rerank,
        verbose=args.verbose,
        answer=args.answer,
        settings=settings,
        source_paths=source_paths,
        collection=args.collection,
        context_expander=context_expander,
        expand_context=args.expand_context,
    )


if __name__ == "__main__":
    sys.exit(main())
