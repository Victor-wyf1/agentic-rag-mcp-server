"""Markdown & PDF structure-aware splitter with heading breadcrumb and table-header preservation.

Solves two classic RAG chunking failure modes on technical & product PDFs:
1. Orphaned specifications: subsection bullets lose their parent heading/model name.
2. Orphaned table rows: multi-row Markdown tables split mid-table lose their column headers.
"""

from __future__ import annotations

import re
from typing import Any, List, Optional, Tuple

from src.libs.splitter.base_splitter import BaseSplitter

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_IMAGE_TAG_RE = re.compile(r"\[IMAGE:\s*[^\]]+\]")


def _is_table_line(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.count("|") >= 2


class StructureAwareSplitter(BaseSplitter):
    """Structure-aware Markdown/PDF splitter preserving headings, tables, and image tags."""

    def __init__(
        self,
        settings: Any,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        prepend_section_path: bool = True,
        **kwargs: Any,
    ) -> None:
        self.settings = settings
        self.prepend_section_path = prepend_section_path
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
        blocks = self._parse_blocks(text)

        heading_stack: List[Tuple[int, str]] = []
        chunks: List[str] = []
        current_parts: List[str] = []
        current_len = 0

        def _breadcrumb() -> str:
            if not self.prepend_section_path or not heading_stack:
                return ""
            trail = " > ".join(title for _, title in heading_stack)
            return f"[Section: {trail}]\n"

        def _flush() -> None:
            nonlocal current_parts, current_len
            if not current_parts:
                return
            joined = "\n\n".join(p for p in current_parts if p.strip()).strip()
            if joined:
                chunks.append(joined)
            current_parts = []
            current_len = 0

        for kind, content in blocks:
            if kind == "heading":
                match = _HEADING_RE.match(content.strip())
                if match:
                    level = len(match.group(1))
                    title = match.group(2).strip()
                    # Flush previous section content when a major heading changes
                    if current_parts and level <= 3:
                        _flush()
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, title))
                if current_len + len(content) + 2 > self.chunk_size and current_parts:
                    _flush()
                current_parts.append(content.strip())
                current_len += len(content) + 2

            elif kind == "table":
                table_chunks = self._split_table_block(content, _breadcrumb())
                for tc in table_chunks:
                    if current_len + len(tc) + 2 <= self.chunk_size:
                        current_parts.append(tc)
                        current_len += len(tc) + 2
                    else:
                        _flush()
                        chunks.append(tc)

            else:  # paragraph or code block
                block_text = content.strip()
                if not block_text:
                    continue
                if current_len + len(block_text) + 2 <= self.chunk_size:
                    current_parts.append(block_text)
                    current_len += len(block_text) + 2
                else:
                    _flush()
                    prefix = _breadcrumb()
                    # Reserve space for section breadcrumb if it fits reasonably
                    effective_prefix = prefix if len(prefix) < self.chunk_size // 3 else ""
                    budget = self.chunk_size - len(effective_prefix)
                    if len(block_text) <= budget:
                        current_parts.append((effective_prefix + block_text).strip())
                        current_len = len(current_parts[0])
                    else:
                        for sub in self._split_long_paragraph(block_text, budget):
                            chunks.append((effective_prefix + sub).strip())

        _flush()
        if not chunks:
            chunks = [text.strip()]
        self.validate_chunks(chunks)
        return chunks

    def _parse_blocks(self, text: str) -> List[Tuple[str, str]]:
        """Segment Markdown text into ('heading' | 'table' | 'code' | 'paragraph', text)."""
        lines = text.splitlines()
        blocks: List[Tuple[str, str]] = []
        i = 0
        n = len(lines)

        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            # Fenced code block
            if stripped.startswith("```"):
                code_lines = [line]
                i += 1
                while i < n:
                    code_lines.append(lines[i])
                    if lines[i].strip().startswith("```"):
                        i += 1
                        break
                    i += 1
                blocks.append(("code", "\n".join(code_lines)))
                continue

            # Heading
            if _HEADING_RE.match(stripped):
                blocks.append(("heading", stripped))
                i += 1
                continue

            # Markdown table block
            if _is_table_line(line):
                table_lines = [line]
                i += 1
                while i < n and (_is_table_line(lines[i]) or _TABLE_SEP_RE.match(lines[i])):
                    table_lines.append(lines[i])
                    i += 1
                blocks.append(("table", "\n".join(table_lines)))
                continue

            # Normal paragraph lines until blank line / heading / table / code fence
            para_lines = [line]
            i += 1
            while i < n:
                nxt = lines[i]
                nxt_s = nxt.strip()
                if (
                    not nxt_s
                    or nxt_s.startswith("```")
                    or _HEADING_RE.match(nxt_s)
                    or _is_table_line(nxt)
                ):
                    break
                para_lines.append(nxt)
                i += 1
            blocks.append(("paragraph", "\n".join(para_lines)))

        return blocks

    def _split_table_block(self, table_text: str, breadcrumb: str) -> List[str]:
        """Split oversized Markdown tables while repeating the header + separator row."""
        prefix = breadcrumb if len(breadcrumb) < self.chunk_size // 3 else ""
        if len(prefix) + len(table_text) <= self.chunk_size:
            return [(prefix + table_text).strip()]

        lines = [ln for ln in table_text.splitlines() if ln.strip()]
        has_header = len(lines) >= 2 and bool(_TABLE_SEP_RE.match(lines[1]))
        header_lines = lines[:2] if has_header else []
        body_lines = lines[2:] if has_header else lines
        header_block = "\n".join(header_lines)
        base_overhead = len(prefix) + (len(header_block) + 1 if header_block else 0)

        # If header itself approaches chunk_size, fall back to safe line batching without header
        if base_overhead >= self.chunk_size - 20:
            header_block = ""
            base_overhead = len(prefix)

        out: List[str] = []
        batch: List[str] = []
        batch_len = base_overhead

        for row in body_lines:
            row_cost = len(row) + 1
            if batch and batch_len + row_cost > self.chunk_size:
                body = "\n".join(batch)
                chunk_str = f"{prefix}{header_block}\n{body}" if header_block else f"{prefix}{body}"
                out.append(chunk_str.strip())
                batch = []
                batch_len = base_overhead

            if base_overhead + len(row) > self.chunk_size:
                # Single extraordinarily wide row
                if batch:
                    body = "\n".join(batch)
                    chunk_str = (
                        f"{prefix}{header_block}\n{body}" if header_block else f"{prefix}{body}"
                    )
                    out.append(chunk_str.strip())
                    batch = []
                    batch_len = base_overhead
                for sub in self._split_long_paragraph(row, max(32, self.chunk_size - len(prefix))):
                    out.append((prefix + sub).strip())
            else:
                batch.append(row)
                batch_len += row_cost

        if batch:
            body = "\n".join(batch)
            chunk_str = f"{prefix}{header_block}\n{body}" if header_block else f"{prefix}{body}"
            out.append(chunk_str.strip())

        return out or [(prefix + table_text).strip()]

    def _split_long_paragraph(self, text: str, max_len: int) -> List[str]:
        """Split a long paragraph along sentence boundaries without cutting [IMAGE: ...] tags."""
        max_len = max(20, max_len)
        step_overlap = min(self.chunk_overlap, max_len // 3)
        sentences = re.split(r"(?<=[。！？.!?\n])\s*", text)
        out: List[str] = []
        buf = ""

        for sent in sentences:
            if not sent:
                continue
            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= max_len:
                buf = candidate
                continue
            if buf:
                out.append(buf)
                buf = ""
            if len(sent) <= max_len:
                buf = sent
            else:
                # Hard slice while keeping [IMAGE: ...] placeholders atomic
                pos = 0
                stride = max(1, max_len - step_overlap)
                while pos < len(sent):
                    end = min(len(sent), pos + max_len)
                    # Avoid slicing inside an [IMAGE: ...] marker
                    for match in _IMAGE_TAG_RE.finditer(sent):
                        if match.start() < end < match.end():
                            end = match.end() if match.end() - pos <= max_len + 40 else match.start()
                            break
                    if end <= pos:
                        end = min(len(sent), pos + max_len)
                    piece = sent[pos:end].strip()
                    if piece:
                        out.append(piece)
                    if end >= len(sent):
                        break
                    pos = max(pos + 1, end - step_overlap)

        if buf:
            out.append(buf)
        return out or [text]
