"""Tests for DeepSeek credential resolution (env var + macOS Keychain)."""

from types import SimpleNamespace

import pytest

from src.core.deepseek_credentials import (
    ENV_VAR,
    KEYCHAIN_SERVICE,
    get_deepseek_api_key,
)
from src.core.openai_credentials import KEYCHAIN_SERVICE as OPENAI_KEYCHAIN_SERVICE
from src.libs.llm.deepseek_llm import DeepSeekLLM


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(ENV_VAR, raising=False)


def _settings(api_key=None):
    return SimpleNamespace(
        llm=SimpleNamespace(
            model="deepseek-chat", temperature=0.0, max_tokens=1024, api_key=api_key
        )
    )


def _fake_security(monkeypatch, *, returncode=0, stdout=""):
    """Patch platform + subprocess and capture the security command used."""
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=returncode, stdout=stdout)

    monkeypatch.setattr("src.core.deepseek_credentials.platform.system", lambda: "Darwin")
    monkeypatch.setattr("src.core.deepseek_credentials.subprocess.run", fake_run)
    return calls


def test_env_var_wins_and_skips_keychain(monkeypatch):
    calls = _fake_security(monkeypatch, stdout="keychain-key\n")
    monkeypatch.setenv(ENV_VAR, "env-key")

    assert get_deepseek_api_key() == "env-key"
    assert calls == []


def test_falls_back_to_keychain(monkeypatch):
    calls = _fake_security(monkeypatch, stdout="  keychain-key  \n")

    assert get_deepseek_api_key() == "keychain-key"
    assert len(calls) == 1
    command = calls[0]
    assert command[0] == "security"
    assert command[1] == "find-generic-password"
    assert KEYCHAIN_SERVICE in command


def test_keychain_miss_returns_none(monkeypatch):
    _fake_security(monkeypatch, returncode=44, stdout="")

    assert get_deepseek_api_key() is None


def test_blank_keychain_value_returns_none(monkeypatch):
    _fake_security(monkeypatch, stdout="   \n")

    assert get_deepseek_api_key() is None


def test_non_macos_without_env_returns_none(monkeypatch):
    calls = _fake_security(monkeypatch, stdout="ignored\n")
    monkeypatch.setattr("src.core.deepseek_credentials.platform.system", lambda: "Linux")

    assert get_deepseek_api_key() is None
    assert calls == []


def test_service_name_does_not_collide_with_openai():
    assert KEYCHAIN_SERVICE != OPENAI_KEYCHAIN_SERVICE


def test_llm_uses_settings_api_key_first(monkeypatch):
    monkeypatch.setattr(
        "src.libs.llm.deepseek_llm.get_deepseek_api_key", lambda: "keychain-key"
    )

    assert DeepSeekLLM(_settings(api_key="settings-key")).api_key == "settings-key"


def test_llm_falls_back_to_keychain(monkeypatch):
    monkeypatch.setattr(
        "src.libs.llm.deepseek_llm.get_deepseek_api_key", lambda: "keychain-key"
    )

    assert DeepSeekLLM(_settings()).api_key == "keychain-key"


def test_llm_error_points_at_keychain_script(monkeypatch):
    monkeypatch.setattr("src.libs.llm.deepseek_llm.get_deepseek_api_key", lambda: None)

    with pytest.raises(ValueError, match="configure_deepseek_keychain"):
        DeepSeekLLM(_settings())
