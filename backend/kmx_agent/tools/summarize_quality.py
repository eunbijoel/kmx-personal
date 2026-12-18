"""Wrap the existing quality functions and add CSV-level descriptive stats."""

from __future__ import annotations

import math
import time
from typing import Any

from manufacturing.io_loader import load_records_from_path
from manufacturing.normalize import build_field_defs, normalize_record
from manufacturing.quality import evaluate_common_quality, summarize_dataset_quality

from kmx_agent.tools.common import tool_result
from kmx_agent.tools.trace_stats import resolve_data_path


def _as_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def _numeric_distributions(records: list[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    keys = sorted({key for row in records for key in row.keys()})
    out: dict[str, dict[str, float | int | None]] = {}
    for key in keys:
        values = [_as_number(row.get(key)) for row in records]
        numbers = [value for value in values if value is not None]
        if not numbers:
            continue
        mean = sum(numbers) / len(numbers)
        variance = sum((value - mean) ** 2 for value in numbers) / len(numbers)
        out[key] = {
            "count": len(numbers),
            "mean": round(mean, 4),
            "min": round(min(numbers), 4),
            "max": round(max(numbers), 4),
            "std": round(math.sqrt(variance), 4),
        }
    return out


def _duplicate_row_count(records: list[dict[str, Any]]) -> int:
    seen: set[tuple[tuple[str, str], ...]] = set()
    duplicates = 0
    for row in records:
        key = tuple(sorted((str(k), str(v)) for k, v in row.items()))
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    return duplicates


def summarize_quality(path_or_name: str) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        path = resolve_data_path(path_or_name)
        records = load_records_from_path(path)
        defs = build_field_defs()
        normalized = [normalize_record(row) for row in records]
        flags = [
            {"index": index, "field": issue.field, "rule": issue.rule, "severity": issue.severity.value}
            for index, row in enumerate(normalized)
            for issue in evaluate_common_quality(row, field_defs=defs)
        ]
        columns = sorted({key for row in records for key in row.keys()})
        missing_total = sum(
            1 for row in records for key in columns if row.get(key) in (None, "")
        )
        cell_count = max(1, len(records) * len(columns)) if columns else 1
        summary = summarize_dataset_quality(normalized)
        return tool_result(
            tool="summarize_quality",
            ok=True,
            data={
                "path": str(path),
                "record_count": len(records),
                "column_count": len(columns),
                "missing_cell_count": missing_total,
                "missing_cell_ratio": round(missing_total / cell_count, 4),
                "duplicate_row_count": _duplicate_row_count(records),
                "numeric_distributions": _numeric_distributions(records),
                "range_flags": flags,
                "summary": summary,
            },
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[str(path)],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="summarize_quality",
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            started=started,
            read_only=True,
            requires_approval=False,
        )
