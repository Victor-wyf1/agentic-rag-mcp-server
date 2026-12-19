"""Tests for resolving query source paths."""

from pathlib import Path

import pytest

from src.core.query_engine.source_scope import resolve_source_paths


def test_none_means_unrestricted_search() -> None:
    assert resolve_source_paths(None) is None


def test_pdf_path_selects_only_that_file(tmp_path: Path) -> None:
    pdf_path = tmp_path / "only.pdf"
    pdf_path.touch()

    assert resolve_source_paths(pdf_path) == [str(pdf_path.resolve())]


def test_directory_selects_nested_pdfs_case_insensitively(tmp_path: Path) -> None:
    first = tmp_path / "first.pdf"
    nested = tmp_path / "nested" / "second.PDF"
    ignored = tmp_path / "notes.txt"
    nested.parent.mkdir()
    first.touch()
    nested.touch()
    ignored.touch()

    assert resolve_source_paths(tmp_path) == sorted(
        [str(first.resolve()), str(nested.resolve())]
    )


def test_nonexistent_path_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        resolve_source_paths(tmp_path / "missing")


def test_non_pdf_file_raises_value_error(tmp_path: Path) -> None:
    text_file = tmp_path / "notes.txt"
    text_file.touch()

    with pytest.raises(ValueError, match="not a PDF"):
        resolve_source_paths(text_file)