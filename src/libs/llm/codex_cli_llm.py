"""LLM provider backed by the locally authenticated Codex CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

from src.libs.llm.base_llm import BaseLLM, ChatResponse, Message


class CodexCLILLMError(RuntimeError):
    """Raised when the Codex CLI cannot produce a response."""


class CodexCLILLM(BaseLLM):
    """Invoke ``codex exec`` using the user's local Codex authentication."""

    def __init__(self, settings: Any, **kwargs: Any) -> None:
        self.model = settings.llm.model
        self.default_timeout = int(kwargs.get("timeout", 300))
        self.codex_bin = os.environ.get("CODEX_BIN") or shutil.which("codex")
        if not self.codex_bin:
            raise ValueError(
                "Codex CLI was not found. Install it and ensure 'codex' is on PATH, "
                "or set CODEX_BIN to its executable path."
            )

    def chat(
        self,
        messages: list[Message],
        trace: Any | None = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.validate_messages(messages)
        prompt = "\n\n".join(f"{message.role.upper()}:\n{message.content}" for message in messages)
        command = [
            self.codex_bin,
            "exec",
            "--json",
            "--skip-git-repo-check",
            prompt,
        ]
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                # Never inherit stdin: under the MCP stdio transport stdin is the
                # JSON-RPC pipe, and a child that reads it blocks forever.
                stdin=subprocess.DEVNULL,
                timeout=int(kwargs.get("timeout", self.default_timeout)),
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise CodexCLILLMError(f"[Codex CLI] command failed: {exc}") from exc

        content = self._extract_response(result.stdout)
        return ChatResponse(content=content, model=self.model, raw_response=result.stdout)

    @staticmethod
    def _extract_response(output: str) -> str:
        messages: list[str] = []
        for line in output.splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            item = event.get("item", {})
            if event.get("type") == "item.completed" and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    messages.append(text.strip())
        if messages:
            return messages[-1]
        if output.strip():
            return output.strip()
        raise CodexCLILLMError("Codex CLI returned no response text.")
