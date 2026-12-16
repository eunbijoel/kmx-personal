"""Gold values computed from the raw file. This module does not call agent tools."""

from __future__ import annotations

import csv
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
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 4) if values else None,
        "max": round(max(values), 4) if values else None,
    }


def zone_deviation(path: Path, step_id: str, zone: str) -> dict[str, float | int | None]:
    gaps = []
    for row in _rows(path):
        if str(row.get("Step ID", "")).strip() != str(step_id):
            continue
        actual, target = _num(row.get(f"TempAct_{zone}")), _num(row.get(f"TempSet_{zone}"))
        if actual is None or target is None:
            continue
        gaps.append(abs(actual - target))
    return {
        "count": len(gaps),
        "mean_abs_deviation": round(sum(gaps) / len(gaps), 4) if gaps else None,
    }
