"""Wrap the existing quality functions. Does not add thresholds."""

from __future__ import annotations

import time
from typing import Any

from manufacturing.io_loader import load_records_from_path
from manufacturing.normalize import build_field_defs, normalize_record
from manufacturing.quality import evaluate_common_quality, summarize_dataset_quality

from kmx_agent.tools.common import tool_result
from kmx_agent.tools.trace_stats import resolve_data_path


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
        return tool_result(
            tool="summarize_quality",
            ok=True,
            data={
                "path": str(path),
                "record_count": len(records),
                "range_flags": flags,
                "summary": summarize_dataset_quality(normalized),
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
