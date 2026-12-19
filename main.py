"""Modular RAG MCP Server - Unified CLI Entry Point.

Starts the official MCP stdio server (`mcp-server` / `python main.py`) after
validating configuration, or runs a non-blocking readiness check (`--check`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

from src.core.settings import DEFAULT_SETTINGS_PATH, SettingsError, load_settings, resolve_path
from src.observability.logger import get_logger


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the MCP server entrypoint."""
    parser = argparse.ArgumentParser(
        prog="mcp-server",
        description="Modular RAG MCP Server (stdio transport).",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_SETTINGS_PATH),
        help="Path to settings YAML file (default: config/settings.yaml).",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio",),
        default="stdio",
        help="MCP transport mode (currently 'stdio').",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate configuration and registered MCP tools, then exit 0.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Validate configuration and launch the MCP server over stdio."""
    args = build_parser().parse_args(argv)
    config_path = resolve_path(Path(args.config))

    try:
        settings = load_settings(config_path)
    except SettingsError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    os.environ["MODULAR_RAG_SETTINGS_PATH"] = str(config_path)

    if args.check:
        from src.mcp_server.protocol_handler import ProtocolHandler, _register_default_tools
        from src.mcp_server.server import SERVER_NAME, SERVER_VERSION

        handler = ProtocolHandler(server_name=SERVER_NAME, server_version=SERVER_VERSION)
        _register_default_tools(handler)
        tool_names = ", ".join(sorted(handler.tools.keys()))
        print(
            f"[OK] {SERVER_NAME} v{SERVER_VERSION} ready "
            f"(config={config_path}, collection={settings.vector_store.collection_name}, "
            f"tools=[{tool_names}])",
            file=sys.stderr,
        )
        return 0

    # Never write plain text to stdout before starting MCP stdio JSON-RPC
    logger = get_logger(log_level=settings.observability.log_level)
    logger.info("Configuration loaded from %s", config_path)

    from src.mcp_server.server import run_stdio_server

    return run_stdio_server()


if __name__ == "__main__":
    sys.exit(main())
