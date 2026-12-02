from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from kmx_agent.tools.common import tool_result
from kmx_agent.tools.inspect_dataset import _load_records, _resolve_path

ROOT_DIR = Path(__file__).resolve().parents[3]


def preprocess_data(path_or_name: str) -> dict[str, Any]:
    """Run KMX manufacturing preprocess on a CSV/JSON dataset (read-only summary)."""
    started = time.perf_counter()
    try:
        path = _resolve_path(path_or_name)
        raw = path.read_bytes()
        from manufacturing.preprocess import preprocess_bytes
    except Exception as exc:  # noqa: BLE001
        try:
            records = _load_records(_resolve_path(path_or_name))
            return tool_result(
                tool="preprocess_data",
                ok=True,
                data={
                    "mode": "fallback_profile_only",
                    "record_count": len(records),
                    "note": f"preprocess_bytes unavailable ({exc}); returned record count only",
                },
                started=started,
                read_only=True,
                requires_approval=False,
                used_data=[path_or_name],
            )
        except Exception as inner:  # noqa: BLE001
            return tool_result(
                tool="preprocess_data",
                ok=False,
                error=str(inner),
                started=started,
                read_only=True,
                requires_approval=False,
            )

    try:
        result = preprocess_bytes(raw, filename=path.name)
        payload = result.to_dict() if hasattr(result, "to_dict") else {"result": str(result)}
        # Keep response compact for LLM tool messages
        compact = {
            "record_count": payload.get("record_count"),
            "quality_counts": payload.get("quality_counts"),
            "robot_rules_applied": payload.get("robot_rules_applied"),
            "field_alias_hits": payload.get("field_alias_hits"),
            "dataset_summary": payload.get("dataset_summary"),
        }
        return tool_result(
            tool="preprocess_data",
            ok=True,
            data={"mode": "manufacturing.preprocess_bytes", "result": compact},
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else path.name],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="preprocess_data",
            ok=False,
            error=str(exc),
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[path.name],
        )
