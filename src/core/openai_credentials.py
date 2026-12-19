"""Credential lookup helpers for OpenAI-backed providers."""

from __future__ import annotations

import os
import platform
import subprocess
from typing import Optional


KEYCHAIN_SERVICE = "modular-rag-mcp-server.openai"


def get_openai_api_key() -> Optional[str]:
    """Return the configured OpenAI key from the environment or macOS Keychain."""
    key = os.environ.get("OPENAI_API_KEY")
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
