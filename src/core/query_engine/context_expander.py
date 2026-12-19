"""Page- and chunk-aware neighboring context expander.

When top retrieved chunks sit on a page boundary or inside a multi-page product
spec/table, critical qualifying context often resides in the immediately
preceding or following chunk of the same document.

CRITICAL PROVENANCE GUARANTEE:
Unlike naive window concatenation (which merges page N-1 text into page N's
string and causes LLM page-citation drift), ContextExpander returns adjacent
sibling chunks as first-class ``RetrievalResult`` entries with their own exact
``chunk_id`` and physical ``page_num`` preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.core.types import RetrievalResult


@dataclass
class ContextExpansionConfig:
    """Configuration for neighboring chunk/page expansion."""

    enabled: bool = True
    expand_top_n: int = 3
    chunk_window: int = 1
    page_window: int = 1
    max_total_results: int = 8
    neighbor_score_decay: float = 0.88


class ContextExpander:
    """Expands top retrieval hits with adjacent chunks from the same source document."""

    def __init__(
        self,
        vector_store: Optional[Any] = None,
        config: Optional[ContextExpansionConfig] = None,
    ) -> None:
        self.vector_store = vector_store
        self.config = config or ContextExpansionConfig()

    def expand(
        self,
        results: List[RetrievalResult],
        *,
        vector_store: Optional[Any] = None,
        max_total_results: Optional[int] = None,
    ) -> List[RetrievalResult]:
        """Return results augmented with same-document neighboring chunks (provenance intact)."""
        if not results or not self.config.enabled:
            return list(results)

        store = vector_store or self.vector_store
        collection_obj = getattr(store, "collection", None)
        if collection_obj is None or not hasattr(collection_obj, "get"):
            return list(results)

        limit = max_total_results or max(len(results), self.config.max_total_results)
        seen_ids = {r.chunk_id for r in results}
        doc_cache: Dict[str, List[RetrievalResult]] = {}

        def _load_doc_siblings(source_path: str) -> List[RetrievalResult]:
            if source_path in doc_cache:
                return doc_cache[source_path]
            try:
                raw = collection_obj.get(
                    where={"source_path": source_path},
                    include=["documents", "metadatas"],
                )
            except Exception:
                doc_cache[source_path] = []
                return []

            ids = raw.get("ids") or []
            docs = raw.get("documents") or []
            metas = raw.get("metadatas") or []
            siblings: List[RetrievalResult] = []
            for idx, cid in enumerate(ids):
                meta = dict(metas[idx] or {}) if idx < len(metas) else {}
                text = (docs[idx] if idx < len(docs) and docs[idx] else meta.get("text", "")) or ""
                if not text:
                    continue
                siblings.append(
                    RetrievalResult(
                        chunk_id=str(cid),
                        score=0.0,
                        text=str(text),
                        metadata=meta,
                    )
                )
            siblings.sort(key=self._sort_key)
            doc_cache[source_path] = siblings
            return siblings

        expanded: List[RetrievalResult] = []
        for rank_idx, anchor in enumerate(results):
            if len(expanded) >= limit:
                break
            expanded.append(anchor)

            if rank_idx >= self.config.expand_top_n:
                continue

            meta = anchor.metadata or {}
            source_path = meta.get("source_path")
            if not isinstance(source_path, str) or not source_path:
                continue

            anchor_cidx = self._as_int(meta.get("chunk_index"))
            anchor_page = self._as_int(meta.get("page_num", meta.get("page")))
            if anchor_cidx is None and anchor_page is None:
                continue

            siblings = _load_doc_siblings(source_path)
            for sib in siblings:
                if len(expanded) >= limit:
                    break
                if sib.chunk_id in seen_ids:
                    continue
                sib_cidx = self._as_int(sib.metadata.get("chunk_index"))
                sib_page = self._as_int(sib.metadata.get("page_num", sib.metadata.get("page")))

                is_neighbor = False
                if (
                    anchor_cidx is not None
                    and sib_cidx is not None
                    and 0 < abs(sib_cidx - anchor_cidx) <= self.config.chunk_window
                ):
                    if (
                        anchor_page is None
                        or sib_page is None
                        or abs(sib_page - anchor_page) <= self.config.page_window
                    ):
                        is_neighbor = True

                if is_neighbor:
                    seen_ids.add(sib.chunk_id)
                    sib_meta = dict(sib.metadata)
                    sib_meta["expanded_from"] = anchor.chunk_id
                    sib_meta["is_context_expansion"] = True
                    expanded.append(
                        RetrievalResult(
                            chunk_id=sib.chunk_id,
                            score=round(anchor.score * self.config.neighbor_score_decay, 6),
                            text=sib.text,
                            metadata=sib_meta,
                        )
                    )

        return expanded

    @staticmethod
    def _as_int(value: Any) -> Optional[int]:
        if isinstance(value, bool) or value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def _sort_key(cls, item: RetrievalResult) -> Tuple[int, int, str]:
        meta = item.metadata or {}
        page = cls._as_int(meta.get("page_num", meta.get("page")))
        cidx = cls._as_int(meta.get("chunk_index"))
        return (
            page if page is not None else 10**9,
            cidx if cidx is not None else 10**9,
            item.chunk_id,
        )
