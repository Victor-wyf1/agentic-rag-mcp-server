"""Resolve a PDF file or directory into indexed source paths."""

from __future__ import annotations

from pathlib import Path
from typing import Optional


def resolve_source_paths(path: str | Path | None) -> Optional[list[str]]:
    """Return canonical PDF paths covered by *path*.

    A PDF path selects exactly that file. A directory selects PDF files
    recursively. ``None`` means no source restriction.
    """
    if path is None:
        return None

    target = Path(path).expanduser()
    if not target.exists():
        raise ValueError(f"Source path does not exist: {target}")

    target = target.resolve()
    if target.is_file():
        if target.suffix.lower() != ".pdf":
            raise ValueError(f"Source file is not a PDF: {target}")
        return [str(target)]

    if not target.is_dir():
        raise ValueError(f"Source path is not a PDF file or directory: {target}")

    pdf_paths = {
        str(file.resolve())
        for pattern in ("*.pdf", "*.PDF")
        for file in target.rglob(pattern)
        if file.is_file()
    }
    return sorted(pdf_paths)