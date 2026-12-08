from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from kmx_agent.domain.adaptation import path_allowed
from kmx_agent.tools.common import tool_result

ROOT_DIR = Path(__file__).resolve().parents[3]


def _resolve_path(path_or_name: str) -> Path:
    raw = Path(path_or_name)
    candidates = [
        raw if raw.is_absolute() else ROOT_DIR / raw,
        ROOT_DIR / "data" / "agent_workbench" / "samples" / path_or_name,
        ROOT_DIR / "data" / "agentic_layer" / "samples" / path_or_name,
        ROOT_DIR / "data" / "samples" / path_or_name,
    ]
    sandbox = (ROOT_DIR / "data").resolve()
    for path in candidates:
        if path.exists() and path.is_file():
            if not path.resolve().is_relative_to(sandbox):
                raise PermissionError(f"Path outside KMX data directory: {path_or_name}")
            return path
    raise FileNotFoundError(f"Dataset not found: {path_or_name}")


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [x for x in payload if isinstance(x, dict)]
        if isinstance(payload, dict) and isinstance(payload.get("records"), list):
            return [x for x in payload["records"] if isinstance(x, dict)]
        raise ValueError("JSON must be a list of objects or {records:[...]}")
    # CSV via manufacturing loader when available
    try:
        from manufacturing.io_loader import load_tabular_bytes
    except Exception:  # noqa: BLE001
        import csv

        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    records, _meta = load_tabular_bytes(path.read_bytes(), filename=path.name)
    return records


def _infer_type(values: list[Any]) -> str:
    non_null = [v for v in values if v not in (None, "")]
    if not non_null:
        return "unknown"
    num = 0
    for v in non_null[:20]:
        try:
            float(v)
            num += 1
        except (TypeError, ValueError):
            pass
    if num == len(non_null[:20]):
        return "number"
    return "string"


def inspect_dataset(
    path_or_name: str,
    *,
    max_rows: int = 5,
    domain_id: str = "general_manufacturing",
    enforce_path_gate: bool = True,
) -> dict[str, Any]:
    """Inspect CSV/JSON manufacturing dataset structure, types, and missingness."""
    started = time.perf_counter()
    gate = path_allowed(path_or_name, domain_id)
    if enforce_path_gate and not gate.get("allowed"):
        return tool_result(
            tool="inspect_dataset",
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
        records = _load_records(path)
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="inspect_dataset",
            ok=False,
            error=str(exc),
            started=started,
            read_only=True,
            requires_approval=False,
        )

    fields: dict[str, list[Any]] = {}
    for row in records:
        for key, value in row.items():
            fields.setdefault(str(key), []).append(value)

    field_stats = []
    for name, values in fields.items():
        missing = sum(1 for v in values if v in (None, ""))
        field_stats.append(
            {
                "field": name,
                "inferred_type": _infer_type(values),
                "missing_ratio": round(missing / max(len(values), 1), 4),
                "distinct_count": len({str(v) for v in values}),
                "sample_values": values[: max(1, max_rows)],
            }
        )

    return tool_result(
        tool="inspect_dataset",
        ok=True,
        data={
            "path": str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else str(path),
            "record_count": len(records),
            "field_count": len(field_stats),
            "fields": field_stats,
            "sample_records": records[:max_rows],
        },
        started=started,
        read_only=True,
        requires_approval=False,
        used_data=[path.name],
    )
