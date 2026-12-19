"""Store the DeepSeek API key in the macOS Keychain without displaying it.

Usage::

    python scripts/configure_deepseek_keychain.py
"""

from __future__ import annotations

import getpass
import os
import platform
import subprocess
import sys
from pathlib import Path

# Ensure project root is on sys.path (consistent with other scripts in scripts/)
_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO_ROOT))

from src.core.deepseek_credentials import KEYCHAIN_SERVICE


def main() -> None:
    if platform.system() != "Darwin":
        print("This command is only supported on macOS.")
        sys.exit(1)

    key = getpass.getpass("DeepSeek API key (input hidden): ").strip()
    if not key:
        print("No API key entered.")
        sys.exit(1)

    result = subprocess.run(
        [
            "security",
            "add-generic-password",
            "-U",
            "-a",
            os.environ.get("USER", ""),
            "-s",
            KEYCHAIN_SERVICE,
            "-w",
            key,
        ],
        check=False,
    )
    if result.returncode != 0:
        print("Could not save the API key to macOS Keychain.")
        sys.exit(result.returncode)
    print("DeepSeek API key saved to macOS Keychain.")


if __name__ == "__main__":
    main()
