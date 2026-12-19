"""Credential lookup helpers for DeepSeek-backed providers.

Mirrors :mod:`src.core.openai_credentials`: the API key is read from the
environment first and then, on macOS, from the login Keychain. This keeps the
key out of plaintext config files and shell history.
"""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Optional

ENV_VAR = "DEEPSEEK_API_KEY"
KEYCHAIN_SERVICE = "modular-rag-mcp-server.deepseek"


def get_deepseek_api_key() -> Optional[str]:
    """Return the configured DeepSeek key from the environment or macOS Keychain."""
    key = os.environ.get(ENV_VAR)
    if key:
        return key

    if platform.system() != "Darwin":
        return None

    result = subprocess.run(
        [
            "security",
            "find-generic-password",
            "-a",
            os.environ.get("USER", ""),
            "-s",
            KEYCHAIN_SERVICE,
            "-w",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    key = result.stdout.strip()
    return key or None
