"""Store the OpenAI API key in the macOS Keychain without displaying it."""

from __future__ import annotations

import getpass
import os
import platform
import subprocess
import sys

from src.core.openai_credentials import KEYCHAIN_SERVICE


def main() -> None:
    if platform.system() != "Darwin":
        print("This command is only supported on macOS.")
        sys.exit(1)

    key = getpass.getpass("OpenAI API key (input hidden): ").strip()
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
    print("OpenAI API key saved to macOS Keychain.")


if __name__ == "__main__":
    main()
