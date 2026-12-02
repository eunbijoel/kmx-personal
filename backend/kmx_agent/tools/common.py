from __future__ import annotations

import time
from typing import Any


def tool_result(
    *,
    tool: str,
    ok: bool,
    data: dict[str, Any] | list[Any] | None = None,
    error: str | None = None,
    started: float,
    read_only: bool,
    requires_approval: bool,
    used_data: list[str] | None = None,
    used_models: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "tool": tool,
        "ok": ok,
        "data": data if data is not None else {},
        "error": error,
        "elapsed_ms": int((time.perf_counter() - started) * 1000),
        "read_only": read_only,
        "requires_approval": requires_approval,
        "used_data": used_data or [],
        "used_models": used_models or [],
    }
