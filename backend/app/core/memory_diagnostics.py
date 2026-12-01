"""Lightweight process memory diagnostics for deployment troubleshooting."""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_PROC_STATUS_PATH = Path("/proc/self/status")


def log_process_memory(stage: str) -> None:
    """Log current and peak resident memory when procfs is available."""

    try:
        status = _PROC_STATUS_PATH.read_text(encoding="utf-8")
    except OSError:
        logger.debug(
            "Process memory diagnostics unavailable at stage=%s",
            stage,
        )
        return

    memory_values: dict[str, str] = {}

    for line in status.splitlines():
        if line.startswith(("VmRSS:", "VmHWM:")):
            key, value = line.split(":", maxsplit=1)
            memory_values[key] = value.strip()

    current_rss = memory_values.get("VmRSS")
    peak_rss = memory_values.get("VmHWM")

    if current_rss is None or peak_rss is None:
        logger.warning(
            "Process memory information incomplete at stage=%s",
            stage,
        )
        return

    logger.info(
        "Process memory | stage=%s | current_rss=%s | peak_rss=%s",
        stage,
        current_rss,
        peak_rss,
    )
