"""Deterministic fixed-length sliding window splitter.

Useful for controlled chunking baselines and uniform character-window indexing.
"""

from __future__ import annotations

from typing import Any, List, Optional

from src.libs.splitter.base_splitter import BaseSplitter


class FixedLengthSplitter(BaseSplitter):
    """Character-count sliding window text splitter."""

    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self.settings = settings
        try:
            ingestion_cfg = settings.ingestion
            self.chunk_size = chunk_size if chunk_size is not None else ingestion_cfg.chunk_size
            self.chunk_overlap = (
                chunk_overlap if chunk_overlap is not None else ingestion_cfg.chunk_overlap
            )
        except AttributeError as exc:
            raise ValueError(
                "Missing ingestion configuration in settings "
                "(expected settings.ingestion.chunk_size and chunk_overlap)."
            ) from exc

        if not isinstance(self.chunk_size, int) or self.chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got: {self.chunk_size}")
        if not isinstance(self.chunk_overlap, int) or self.chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got: {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})"
            )

    def split_text(
        self,
        text: str,
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[str]:
        self.validate_text(text)
        step = self.chunk_size - self.chunk_overlap
        chunks: List[str] = []
        pos = 0
        text_len = len(text)
        while pos < text_len:
            window = text[pos : pos + self.chunk_size].strip()
            if window:
                chunks.append(window)
            if pos + self.chunk_size >= text_len:
                break
            pos += step

        if not chunks:
            chunks = [text.strip()]
        self.validate_chunks(chunks)
        return chunks
