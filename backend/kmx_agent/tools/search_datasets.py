from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from kmx_agent.tools.common import tool_result

ROOT_DIR = Path(__file__).resolve().parents[3]
CATALOG_PATH = ROOT_DIR / "data" / "control_plane" / "catalog.json"
SAMPLES_DIRS = [
    ROOT_DIR / "data" / "agent_workbench" / "samples",
    ROOT_DIR / "data" / "agentic_layer" / "samples",
]


def _catalog_items() -> list[dict[str, Any]]:
    if not CATALOG_PATH.exists():
        return []
    payload = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict):
        for key in ("datasets", "items", "catalog"):
            rows = payload.get(key)
            if isinstance(rows, list):
                return [x for x in rows if isinstance(x, dict)]
    return []


def _sample_files() -> list[dict[str, str]]:
    out = []
    for folder in SAMPLES_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() in {".json", ".csv"}:
                out.append({"name": path.name, "path": str(path.relative_to(ROOT_DIR))})
    return out


def search_datasets(query: str, *, domain_keywords: list[str] | None = None) -> dict[str, Any]:
    """Search KMX catalog entries and local sample datasets by keyword."""
    started = time.perf_counter()
    q = (query or "").strip().lower()
    tokens = [t for t in q.replace(",", " ").split() if t]
    keywords = [k.lower() for k in (domain_keywords or []) if k]

    hits: list[dict[str, Any]] = []
    for item in _catalog_items():
        blob = json.dumps(item, ensure_ascii=False).lower()
        score = 0
        if tokens and all(t in blob for t in tokens):
            score += 2
        elif tokens and any(t in blob for t in tokens):
            score += 1
        if keywords and any(k in blob for k in keywords):
            score += 1
        if score > 0 or (not tokens and not keywords):
            hits.append(
                {
                    "source": "catalog",
                    "score": score,
                    "dataset_id": item.get("dataset_id") or item.get("id") or item.get("title"),
                    "title": item.get("title") or item.get("name"),
                    "summary": item.get("description") or item.get("summary") or "",
                }
            )

    for sample in _sample_files():
        blob = f"{sample['name']} {sample['path']}".lower()
        score = 0
        if tokens and any(t in blob for t in tokens):
            score += 2
        if keywords and any(k in blob for k in keywords):
            score += 1
        if score > 0 or (not tokens and not keywords):
            hits.append({"source": "sample", "score": score, **sample})

    hits.sort(key=lambda row: (-int(row.get("score") or 0), str(row.get("title") or row.get("name") or "")))
    return tool_result(
        tool="search_datasets",
        ok=True,
        data={"query": query, "count": len(hits), "hits": hits[:40]},
        started=started,
        read_only=True,
        requires_approval=False,
        used_data=[str(CATALOG_PATH.relative_to(ROOT_DIR))],
    )
