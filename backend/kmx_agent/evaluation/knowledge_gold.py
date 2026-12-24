"""Gold values computed from the raw file. This module does not call agent tools."""

from __future__ import annotations

import csv
import math
from pathlib import Path


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _num(value: str | None) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def step_mean_max(path: Path, step_id: str, column: str) -> dict[str, float | int | None]:
    values = [
        number
        for row in _rows(path)
        if str(row.get("Step ID", "")).strip() == str(step_id)
        for number in [_num(row.get(column))]
        if number is not None
    ]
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


def zone_deviation(
    path: Path,
    step_id: str,
    zone: str,
    *,
    abs_threshold: float | None = None,
) -> dict[str, float | int | None]:
    signed: list[float] = []
    absolute: list[float] = []
    for row in _rows(path):
        if str(row.get("Step ID", "")).strip() != str(step_id):
            continue
        actual, target = _num(row.get(f"TempAct_{zone}")), _num(row.get(f"TempSet_{zone}"))
        if actual is None or target is None:
            continue
        delta = actual - target
        signed.append(delta)
        absolute.append(abs(delta))
    out: dict[str, float | int | None] = {
        "count": len(absolute),
        "mean_signed_deviation": round(sum(signed) / len(signed), 4) if signed else None,
        "mean_abs_deviation": round(sum(absolute) / len(absolute), 4) if absolute else None,
        "max_abs_deviation": round(max(absolute), 4) if absolute else None,
    }
    if abs_threshold is not None:
        out["abs_threshold"] = float(abs_threshold)
        out["threshold_exceed_count"] = sum(1 for value in absolute if value > float(abs_threshold))
    return out


def steel_group_count(path: Path, column: str, label: str) -> int:
    return sum(1 for row in _rows(path) if str(row.get(column) or "") == label)


def steel_group_mean(path: Path, group_column: str, label: str, value_column: str) -> float | None:
    values = [
        number
        for row in _rows(path)
        if str(row.get(group_column) or "") == label
        for number in [_num(row.get(value_column))]
        if number is not None
    ]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def steel_snapshot(path: Path) -> dict[str, float | int | str]:
    """Steel-table gold from the CSV only. Does not call agent tools."""
    rows = _rows(path)
    usage = [number for row in rows if (number := _num(row.get("Usage_kWh"))) is not None]
    by_load: dict[str, int] = {}
    by_week: dict[str, list[float]] = {}
    for row in rows:
        label = str(row.get("Load_Type") or "")
        by_load[label] = by_load.get(label, 0) + 1
        week = str(row.get("WeekStatus") or "")
        value = _num(row.get("Usage_kWh"))
        if value is not None:
            by_week.setdefault(week, []).append(value)
    quality = quality_snapshot(path)
    return {
        **quality,
        "mean_usage_kwh": round(sum(usage) / len(usage), 4) if usage else None,
        "max_usage_kwh": round(max(usage), 4) if usage else None,
        "maximum_load_rows": by_load.get("Maximum_Load", 0),
        "weekend_mean_usage_kwh": round(sum(by_week["Weekend"]) / len(by_week["Weekend"]), 4)
        if by_week.get("Weekend")
        else None,
        "weekday_mean_usage_kwh": round(sum(by_week["Weekday"]) / len(by_week["Weekday"]), 4)
        if by_week.get("Weekday")
        else None,
    }


def quality_snapshot(path: Path) -> dict[str, float | int]:
    rows = _rows(path)
    columns = list(rows[0].keys()) if rows else []
    missing = sum(1 for row in rows for key in columns if str(row.get(key, "")).strip() == "")
    seen: set[tuple[tuple[str, str], ...]] = set()
    duplicates = 0
    for row in rows:
        key = tuple(sorted((str(k), str(v)) for k, v in row.items()))
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
    cell_count = max(1, len(rows) * len(columns)) if columns else 1
    return {
        "record_count": len(rows),
        "column_count": len(columns),
        "missing_cell_count": missing,
        "missing_cell_ratio": round(missing / cell_count, 4),
        "duplicate_row_count": duplicates,
    }
