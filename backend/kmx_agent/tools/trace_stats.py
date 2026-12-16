"""Read-only trace statistics. No process limits and no learned model."""

from __future__ import annotations

import csv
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


def trace_step_summary(path_or_name: str, step_id: str, column: str) -> dict[str, Any]:
    """Row count, mean, and max of one numeric column inside one step."""
    started = time.perf_counter()
    try:
        path, rows = _open_csv(path_or_name)
        if rows and column not in rows[0]:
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
            "count": len(values),
            "mean": round(sum(values) / len(values), 4) if values else None,
            "max": round(max(values), 4) if values else None,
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


def setpoint_deviation(path_or_name: str, step_id: str, zone: str) -> dict[str, Any]:
    """Mean absolute TempAct minus TempSet for one zone inside one step."""
    started = time.perf_counter()
    try:
        if zone not in {"C", "U", "CU", "CL", "L"}:
            raise ValueError(f"Unknown zone {zone!r}")
        act_name, set_name = f"TempAct_{zone}", f"TempSet_{zone}"
        path, rows = _open_csv(path_or_name)
        header = rows[0] if rows else {}
        for name in (act_name, set_name):
            if rows and name not in header:
                raise KeyError(f"Column {name!r} is not in the header")
        gaps: list[float] = []
        for row in rows:
            if str(row.get("Step ID", "")).strip() != str(step_id).strip():
                continue
            actual, target = _number(row.get(act_name)), _number(row.get(set_name))
            if actual is None or target is None:
                continue
            gaps.append(abs(actual - target))
        data = {
            "path": str(path),
            "step_id": str(step_id),
            "zone": zone,
            "count": len(gaps),
            "mean_abs_deviation": round(sum(gaps) / len(gaps), 4) if gaps else None,
        }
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
