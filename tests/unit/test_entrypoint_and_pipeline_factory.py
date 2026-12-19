"""Unit tests for unified entrypoint (main.py) and retrieval pipeline factory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import main as main_entry
from src.core.openai_credentials import KEYCHAIN_SERVICE, get_openai_api_key
from src.core.query_engine.pipeline_factory import (
    build_retrieval_pipeline,
    generate_grounded_answer,
    resolve_collection_name,
)
from src.core.settings import load_settings


@pytest.mark.unit
def test_main_check_succeeds_with_default_config() -> None:
    """`python main.py --check` validates config and exits 0 without blocking."""
    exit_code = main_entry.main(["--check"])
    assert exit_code == 0


@pytest.mark.unit
def test_main_returns_1_on_missing_config(tmp_path: Path) -> None:
    """`python main.py --config missing.yaml` exits with status 1."""
    missing = tmp_path / "does_not_exist.yaml"
    exit_code = main_entry.main(["--config", str(missing), "--check"])
    assert exit_code == 1


@pytest.mark.unit
def test_load_settings_honors_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """load_settings() honors MODULAR_RAG_SETTINGS_PATH when path is omitted."""
    base_yaml = Path("config/settings.yaml").read_text(encoding="utf-8")
    custom_yaml = base_yaml.replace('collection_name: "knowledge_hub"', 'collection_name: "custom_env_hub"')
    custom_file = tmp_path / "custom.yaml"
    custom_file.write_text(custom_yaml, encoding="utf-8")

    monkeypatch.setenv("MODULAR_RAG_SETTINGS_PATH", str(custom_file))
    loaded = load_settings()
    assert loaded.vector_store.collection_name == "custom_env_hub"


@pytest.mark.unit
def test_resolve_collection_name_precedence() -> None:
    """Explicit collection wins over settings.vector_store.collection_name over fallback."""
    fake_settings = SimpleNamespace(vector_store=SimpleNamespace(collection_name="knowledge_hub"))
    assert resolve_collection_name(fake_settings, "apple_cn") == "apple_cn"
    assert resolve_collection_name(fake_settings, None) == "knowledge_hub"
    assert resolve_collection_name(None, None, fallback="default") == "default"


@pytest.mark.unit
def test_build_retrieval_pipeline_wires_semantic_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_retrieval_pipeline attaches SemanticQueryExtractor consistently."""
    settings = load_settings("config/settings.yaml")
    fake_vs = MagicMock()
    fake_emb = MagicMock()
    fake_reranker = MagicMock()

    monkeypatch.setattr(
        "src.core.query_engine.pipeline_factory.VectorStoreFactory.create",
        lambda s, collection_name=None: fake_vs,
    )

    bundle = build_retrieval_pipeline(
        settings=settings,
        collection="unit_test_col",
        use_semantic_extractor=True,
        embedding_client=fake_emb,
        reranker=fake_reranker,
    )
    assert bundle.collection == "unit_test_col"
    assert bundle.query_processor.semantic_extractor is not None
    assert bundle.sparse_retriever.default_collection == "unit_test_col"


@pytest.mark.unit
def test_generate_grounded_answer_empty_results_abstains() -> None:
    """Empty retrieval results deterministically abstain without calling LLM."""
    ans = generate_grounded_answer(settings=MagicMock(), query="未知问题", results=[])
    assert "未找到" in ans


@pytest.mark.unit
def test_openai_credentials_env_and_keychain(monkeypatch: pytest.MonkeyPatch) -> None:
    """OpenAI credentials check env first, then macOS Keychain."""
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="kc-openai-key\n")

    monkeypatch.setattr("src.core.openai_credentials.platform.system", lambda: "Darwin")
    monkeypatch.setattr("src.core.openai_credentials.subprocess.run", fake_run)

    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    assert get_openai_api_key() == "env-openai-key"
    assert calls == []

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert get_openai_api_key() == "kc-openai-key"
    assert len(calls) == 1
    assert KEYCHAIN_SERVICE in calls[0]
