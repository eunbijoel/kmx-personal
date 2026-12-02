"""Lightweight domain-aware task classification (Phase 4 starter).

Distinguishes Deep Agents default tool loop from KMX domain orchestration hints.
"""

from __future__ import annotations

from typing import Any


def classify_task(prompt: str) -> dict[str, Any]:
    text = (prompt or "").lower()
    if any(k in text for k in ("전처리", "preprocess", "normalize", "quality")):
        task = "preprocess"
        tools = ["preprocess_data", "inspect_dataset"]
        mode = "processing_workflow"
    elif any(k in text for k in ("inspect", "구조", "필드", "schema", "analyze")):
        task = "inspect"
        tools = ["inspect_dataset"]
        mode = "single_agent"
    elif any(k in text for k in ("search", "검색", "catalog", "찾", "dataset")):
        task = "search"
        tools = ["search_datasets"]
        mode = "single_agent"
    else:
        task = "general"
        tools = ["search_datasets", "inspect_dataset", "preprocess_data"]
        mode = "single_agent"

    return {
        "task": task,
        "suggested_tools": tools,
        "execution_mode": mode,
        "deep_agents_default_loop": True,
        "domain_orchestration": "task_classification_v1",
        "rationale": f"Keyword classification selected task={task}",
    }


def filter_tools_by_domain(suggested: list[str], allowed: list[str]) -> dict[str, Any]:
    allowed_set = set(allowed)
    selected = [t for t in suggested if t in allowed_set]
    denied = [t for t in suggested if t not in allowed_set]
    return {
        "selected_tools": selected or list(allowed),
        "denied_tools": denied,
        "allowed_tools": allowed,
    }
