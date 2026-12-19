"""Concurrency configuration shared by the transform stages.

Each transform stage calls the LLM once per chunk (or per image), so the worker
count directly controls ingestion wall-clock time. Resolution order:

    1. ``INGESTION_MAX_WORKERS`` environment variable (global override)
    2. ``ingestion.<stage_key>.max_workers`` in settings.yaml
    3. ``ingestion.max_workers`` in settings.yaml
    4. the stage's ``DEFAULT_MAX_WORKERS``

Using an environment variable means concurrency can be tuned per run without
editing configuration files.
"""

from __future__ import annotations

import os
from typing import Any, Optional

from src.observability.logger import get_logger

logger = get_logger(__name__)

MAX_WORKERS_ENV_VAR = "INGESTION_MAX_WORKERS"


def _config_value(settings: Any, stage_key: Optional[str], field: str) -> Any:
    """Read ``ingestion[.stage_key].field`` from dataclass or dict settings."""
    ingestion = getattr(settings, "ingestion", None)
    if ingestion is None and isinstance(settings, dict):
        ingestion = settings.get("ingestion")
    if ingestion is None:
        return None

    if stage_key is None:
        config = ingestion
    elif isinstance(ingestion, dict):
        config = ingestion.get(stage_key)
    else:
        config = getattr(ingestion, stage_key, None)

    if config is None:
        return None
    if isinstance(config, dict):
        return config.get(field)
    return getattr(config, field, None)


def resolve_max_workers(settings: Any, stage_key: str, default: int) -> int:
    """Resolve the LLM concurrency limit for a transform stage.

    Args:
        settings: Application settings (dataclass or mapping).
        stage_key: Stage config key, e.g. ``chunk_refiner``.
        default: Fallback worker count for this stage.

    Returns:
        Positive worker count.
    """
    env_value = os.environ.get(MAX_WORKERS_ENV_VAR)
    if env_value:
        parsed: Optional[int]
        try:
            parsed = int(env_value)
        except (TypeError, ValueError):
            parsed = None
        if parsed is not None and parsed > 0:
            return parsed
        logger.warning(
            "Ignoring %s=%r (expected a positive integer); using settings/default",
            MAX_WORKERS_ENV_VAR,
            env_value,
        )

    for value in (
        _config_value(settings, stage_key, "max_workers"),
        _config_value(settings, None, "max_workers"),
    ):
        if isinstance(value, bool):
            continue
        if isinstance(value, int) and value > 0:
            return value

    return default
