"""Single-Shot Hybrid RAG Baseline on the exact same LLM, Embedding, and indexes.

Control variable discipline:
- Same LLM: ``deepseek-chat`` (``temperature=0``)
- Same Embedding: ``text-embedding-ada-002``
- Same Vector + BM25 collections: ``ChromaDB + BM25Indexer + RRFFusion``
- Single-Shot Architecture: 1 monolithic retrieval pass (``top_k=5``) -> 1 LLM synthesis pass
  (no multi-query Send decomposition, no CRAG sufficiency/conflict loop, no neighbor-page
  ContextExpander, no deterministic citation/provenance gate).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from src.core.query_engine.dense_retriever import create_dense_retriever
from src.core.query_engine.hybrid_search import create_hybrid_search
from src.core.query_engine.query_processor import QueryProcessor
from src.core.query_engine.sparse_retriever import create_sparse_retriever
from src.core.settings import Settings, load_settings, resolve_path
from src.ingestion.storage.bm25_indexer import BM25Indexer
from src.libs.embedding.embedding_factory import EmbeddingFactory
from src.libs.llm import LLMFactory
from src.libs.llm.base_llm import BaseLLM, Message
from src.libs.vector_store.vector_store_factory import VectorStoreFactory


class SingleShotHybridBaseline:
    """Standard 1-pass Hybrid Search (Dense + BM25 + RRF, top_k=5) + LLM Generation baseline."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        llm: Optional[BaseLLM] = None,
        top_k: int = 5,
    ) -> None:
        self.settings = settings or load_settings()
        self.llm = llm or LLMFactory.create(self.settings)
        self.top_k = top_k
        self._embedding_client = EmbeddingFactory.create(self.settings)
        self._searches: Dict[str, Any] = {}

    def _get_search(self, collection: str):
        if collection not in self._searches:
            vs = VectorStoreFactory.create(self.settings, collection_name=collection)
            dense = create_dense_retriever(
                settings=self.settings,
                embedding_client=self._embedding_client,
                vector_store=vs,
            )
            bm25 = BM25Indexer(index_dir=str(resolve_path(f"data/db/bm25/{collection}")))
            sparse = create_sparse_retriever(
                settings=self.settings,
                bm25_indexer=bm25,
                vector_store=vs,
            )
            sparse.default_collection = collection
            qp = QueryProcessor()
            self._searches[collection] = create_hybrid_search(
                settings=self.settings,
                query_processor=qp,
                dense_retriever=dense,
                sparse_retriever=sparse,
            )
        return self._searches[collection]

    def ask(self, query: str, collection: str) -> Dict[str, Any]:
        """Execute a single-shot top-k retrieval + single LLM generation pass."""
        t0 = time.perf_counter()
        hybrid = self._get_search(collection)
        raw = hybrid.search(query=query, top_k=self.top_k, return_details=False)
        results = raw if isinstance(raw, list) else raw.results

        retrieved_files: Set[str] = set()
        retrieved_pages_by_file: Dict[str, List[int]] = {}
        context_parts: List[str] = []
        citations: List[Dict[str, Any]] = []

        for idx, r in enumerate(results[: self.top_k], start=1):
            meta = r.metadata or {}
            src_path = str(meta.get("source_path", meta.get("source", "")))
            src_file = Path(src_path).name if src_path else "unknown.pdf"
            raw_p = meta.get("page_num", meta.get("page"))
            pnum = int(raw_p) if isinstance(raw_p, (int, float)) and not isinstance(raw_p, bool) else None
            if pnum is None and isinstance(raw_p, str) and raw_p.isdigit():
                pnum = int(raw_p)

            retrieved_files.add(src_file)
            if pnum is not None:
                pages = retrieved_pages_by_file.setdefault(src_file, [])
                if pnum not in pages:
                    pages.append(pnum)

            page_str = f", 第 {pnum} 页" if pnum is not None else ""
            context_parts.append(f"[Source {idx}: {src_file}{page_str}]\n{r.text}")
            citations.append(
                {
                    "evidence_id": f"S{idx}",
                    "source_file": src_file,
                    "source_path": src_path,
                    "page_num": pnum,
                    "chunk_id": r.chunk_id,
                }
            )

        prompt = (
            "请仅根据下方提供的检索文档片段回答用户问题。如果片段中没有足够信息，请明确说明资料未说明，不要猜测。"
            "回答中请标注引用的 PDF 文件名和物理页码（例如：`xxx.pdf，第 X 页`）。\n\n"
            f"问题：\n{query}\n\n"
            "文档片段：\n" + ("\n\n".join(context_parts) if context_parts else "（未检索到片段）")
        )
        resp = self.llm.chat(
            [
                Message(role="system", content="You are a helpful RAG assistant."),
                Message(role="user", content=prompt),
            ],
            temperature=0.0,
            max_tokens=1400,
        )
        usage = getattr(resp, "usage", None) or {}
        pt = int(usage.get("prompt_tokens", 0) or 0)
        ct = int(usage.get("completion_tokens", 0) or 0)
        tt = int(usage.get("total_tokens", pt + ct) or (pt + ct))
        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "query": query,
            "collection": collection,
            "route": "single_shot_baseline",
            "abstained": False,
            "answer": resp.content,
            "citations": citations,
            "invalid_citations_removed": [],
            "inline_page_repairs": [],
            "retrieval_rounds": 1,
            "sub_queries_executed": [query],
            "retrieved_files": sorted(retrieved_files),
            "retrieved_pages_by_file": retrieved_pages_by_file,
            "total_elapsed_ms": elapsed,
            "usage_tokens": {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": tt,
            },
        }
