from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from kmx_agent.domain.adaptation import apply_preprocess_domain_rules, path_allowed
from kmx_agent.tools.common import tool_result
from kmx_agent.tools.inspect_dataset import _load_records, _resolve_path

ROOT_DIR = Path(__file__).resolve().parents[3]


def preprocess_data(
    path_or_name: str,
    *,
    domain_id: str = "general_manufacturing",
    enforce_path_gate: bool = True,
) -> dict[str, Any]:
    """Run KMX manufacturing preprocess on a CSV/JSON dataset (read-only summary)."""
    started = time.perf_counter()
    gate = path_allowed(path_or_name, domain_id)
    if enforce_path_gate and not gate.get("allowed"):
        return tool_result(
            tool="preprocess_data",
            ok=False,
            error=gate.get("reason") or "path not allowed for domain",
            data={"domain_constraint": gate},
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[path_or_name],
        )

    try:
        path = _resolve_path(path_or_name)
        raw = path.read_bytes()
        from manufacturing.preprocess import preprocess_bytes
    except Exception as exc:  # noqa: BLE001
        try:
            records = _load_records(_resolve_path(path_or_name))
            base = {
                "mode": "fallback_profile_only",
                "record_count": len(records),
                "note": f"preprocess_bytes unavailable ({exc}); returned record count only",
                "result": {},
            }
            return tool_result(
                tool="preprocess_data",
                ok=True,
                data=apply_preprocess_domain_rules(base, domain_id=domain_id),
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
        compact = {
            "record_count": payload.get("record_count"),
            "quality_counts": payload.get("quality_counts"),
            "robot_rules_applied": payload.get("robot_rules_applied"),
            "field_alias_hits": payload.get("field_alias_hits"),
            "dataset_summary": payload.get("dataset_summary"),
        }
        data = apply_preprocess_domain_rules(
            {"mode": "manufacturing.preprocess_bytes", "result": compact},
            domain_id=domain_id,
        )
        return tool_result(
            tool="preprocess_data",
            ok=True,
            data=data,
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
