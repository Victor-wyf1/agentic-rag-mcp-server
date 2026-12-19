"""Tests for transform concurrency resolution (env var / settings / default)."""

from types import SimpleNamespace

import pytest

from src.ingestion.transform.concurrency import (
    MAX_WORKERS_ENV_VAR,
    resolve_max_workers,
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(MAX_WORKERS_ENV_VAR, raising=False)


def test_default_used_when_nothing_configured():
    assert resolve_max_workers(None, "chunk_refiner", 7) == 7
    assert resolve_max_workers(SimpleNamespace(), "chunk_refiner", 7) == 7


def test_env_var_overrides_settings(monkeypatch):
    monkeypatch.setenv(MAX_WORKERS_ENV_VAR, "17")

    assert resolve_max_workers(_stage_settings(3), "chunk_refiner", 7) == 17


def test_invalid_env_var_falls_back_to_settings(monkeypatch):
    for bad in ("abc", "0", "-4", "3.5"):
        monkeypatch.setenv(MAX_WORKERS_ENV_VAR, bad)
        assert resolve_max_workers(_stage_settings(4), "chunk_refiner", 7) == 4


def test_stage_level_setting_wins_over_ingestion_level():
    settings = SimpleNamespace(
        ingestion=SimpleNamespace(max_workers=6, chunk_refiner={"max_workers": 11})
    )

    assert resolve_max_workers(settings, "chunk_refiner", 7) == 11


def test_ingestion_level_setting_used_as_fallback():
    settings = SimpleNamespace(ingestion=SimpleNamespace(max_workers=9))

    assert resolve_max_workers(settings, "chunk_refiner", 7) == 9


def test_dict_style_settings_supported():
    settings = {"ingestion": {"chunk_refiner": {"max_workers": 13}}}

    assert resolve_max_workers(settings, "chunk_refiner", 7) == 13


def test_non_positive_and_boolean_values_ignored():
    settings = SimpleNamespace(
        ingestion=SimpleNamespace(max_workers=True, chunk_refiner={"max_workers": 0})
    )

    assert resolve_max_workers(settings, "chunk_refiner", 7) == 7


def test_missing_stage_key_does_not_raise():
    settings = SimpleNamespace(ingestion=SimpleNamespace())

    assert resolve_max_workers(settings, "image_captioner", 5) == 5


def _stage_settings(workers: int):
    return SimpleNamespace(
        ingestion=SimpleNamespace(chunk_refiner={"max_workers": workers})
    )
