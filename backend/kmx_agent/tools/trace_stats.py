"""Read-only trace statistics. No process limits and no learned model."""

from __future__ import annotations

import csv
import math
import os
import time
from pathlib import Path
from typing import Any

from kmx_agent.tools.common import tool_result

ROOT = Path(__file__).resolve().parents[3]


def allowed_roots() -> tuple[Path, ...]:
    roots = [(ROOT / "data").resolve()]
    extra = os.environ.get("KMX_EXTRA_DATA_ROOT")
    if extra:
        roots.append(Path(extra).resolve())
    return tuple(roots)


def resolve_data_path(path_or_name: str) -> Path:
    path = Path(path_or_name)
    if not path.is_absolute():
        path = ROOT / path
    path = path.resolve()
    if not any(path == root or root in path.parents for root in allowed_roots()):
        raise PermissionError(f"Path outside the KMX data roots: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _open_csv(path_or_name: str) -> tuple[Path, list[dict[str, str]]]:
    path = resolve_data_path(path_or_name)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return path, rows


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None, "std": None}
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return {
        "count": len(values),
        "mean": round(mean, 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
        "std": round(math.sqrt(variance), 4),
    }


def trace_step_summary(path_or_name: str, step_id: str, column: str) -> dict[str, Any]:
    """Row count, mean, min, max, and population std of one numeric column inside one step."""
    started = time.perf_counter()
    try:
        path, rows = _open_csv(path_or_name)
        if not rows:
            raise ValueError("CSV has no data rows")
        if "Step ID" not in rows[0]:
            raise KeyError(
                "Column 'Step ID' is not in the header; process-step summary is unsupported for this file"
            )
        if column not in rows[0]:
            raise KeyError(f"Column {column!r} is not in the header")
        values = [
            number
            for row in rows
            if str(row.get("Step ID", "")).strip() == str(step_id).strip()
            for number in [_number(row.get(column))]
            if number is not None
        ]
        data = {
            "path": str(path),
            "step_id": str(step_id),
            "column": column,
            **_stats(values),
        }
        return tool_result(
            tool="trace_step_summary",
            ok=True,
            data=data,
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[str(path)],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="trace_step_summary",
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            started=started,
            read_only=True,
            requires_approval=False,
        )


def setpoint_deviation(
    path_or_name: str,
    step_id: str,
    zone: str,
    abs_threshold: float | None = None,
) -> dict[str, Any]:
    """TempAct − TempSet stats for one zone inside one step. Does not invent setpoint columns."""
    started = time.perf_counter()
    try:
        if zone not in {"C", "U", "CU", "CL", "L"}:
            raise ValueError(f"Unknown zone {zone!r}")
        act_name, set_name = f"TempAct_{zone}", f"TempSet_{zone}"
        path, rows = _open_csv(path_or_name)
        if not rows:
            raise ValueError("CSV has no data rows")
        header = rows[0]
        if "Step ID" not in header:
            raise KeyError(
                "Column 'Step ID' is not in the header; setpoint deviation by step is unsupported for this file"
            )
        missing = [name for name in (act_name, set_name) if name not in header]
        if missing:
            raise KeyError(
                "Setpoint/actual columns missing: "
                + ", ".join(missing)
                + ". No synthetic setpoint values were generated."
            )
        signed: list[float] = []
        absolute: list[float] = []
        for row in rows:
            if str(row.get("Step ID", "")).strip() != str(step_id).strip():
                continue
            actual, target = _number(row.get(act_name)), _number(row.get(set_name))
            if actual is None or target is None:
                continue
            delta = actual - target
            signed.append(delta)
            absolute.append(abs(delta))
        data: dict[str, Any] = {
            "path": str(path),
            "step_id": str(step_id),
            "zone": zone,
            "actual_column": act_name,
            "setpoint_column": set_name,
            "count": len(absolute),
            "mean_signed_deviation": round(sum(signed) / len(signed), 4) if signed else None,
            "mean_abs_deviation": round(sum(absolute) / len(absolute), 4) if absolute else None,
            "max_abs_deviation": round(max(absolute), 4) if absolute else None,
        }
        if abs_threshold is not None:
            threshold = float(abs_threshold)
            exceed = sum(1 for value in absolute if value > threshold)
            data["abs_threshold"] = threshold
            data["threshold_exceed_count"] = exceed
            data["threshold_rule_class"] = "experimental_rule"
            data["threshold_note"] = (
                "Threshold is an evaluation setting, not an official ALD fault criterion."
            )
        return tool_result(
            tool="setpoint_deviation",
            ok=True,
            data=data,
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[str(path)],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="setpoint_deviation",
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            started=started,
            read_only=True,
            requires_approval=False,
        )


def group_summary(
    path_or_name: str,
    group_column: str,
    value_column: str | None = None,
) -> dict[str, Any]:
    """Counts per label of one column, plus optional numeric stats of a second column.

    The caller must name both columns. This tool does not map industrial terms.
    """
    started = time.perf_counter()
    try:
        path, rows = _open_csv(path_or_name)
        if not rows:
            raise ValueError("CSV has no data rows")
        header = rows[0]
        if group_column not in header:
            raise KeyError(f"Column {group_column!r} is not in the header")
        if value_column and value_column not in header:
            raise KeyError(f"Column {value_column!r} is not in the header")
        grouped: dict[str, list[float]] = {}
        counts: dict[str, int] = {}
        for row in rows:
            label = str(row.get(group_column, "")).strip()
            counts[label] = counts.get(label, 0) + 1
            if value_column:
                number = _number(row.get(value_column))
                if number is not None:
                    grouped.setdefault(label, []).append(number)
        groups = []
        for label in sorted(counts):
            item: dict[str, Any] = {"label": label, "count": counts[label]}
            if value_column:
                item.update(_stats(grouped.get(label) or []))
            groups.append(item)
        return tool_result(
            tool="group_summary",
            ok=True,
            data={
                "path": str(path),
                "group_column": group_column,
                "value_column": value_column,
                "groups": groups,
            },
            started=started,
            read_only=True,
            requires_approval=False,
            used_data=[str(path)],
        )
    except Exception as exc:  # noqa: BLE001
        return tool_result(
            tool="group_summary",
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            started=started,
            read_only=True,
            requires_approval=False,
        )
