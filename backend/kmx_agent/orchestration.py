"""Domain-aware task classification and tool selection.

Baseline: keyword classification (deterministic).
Optional: LLM tool selection via Ollama generate_json (advisory; filtered by domain).
"""

from __future__ import annotations

import json
from typing import Any

from kmx_agent.tools.registry import TOOL_SPECS


def classify_task(prompt: str) -> dict[str, Any]:
    """Keyword baseline classifier."""
    text = (prompt or "").lower()
    if any(k in text for k in ("전처리", "preprocess", "normalize", "quality")):
        task = "preprocess"
        tools = ["preprocess_data", "inspect_dataset"]
        mode = "processing_workflow"
    elif any(k in text for k in ("inspect", "구조", "필드", "schema", "analyze", "확인")):
        task = "inspect"
        tools = ["inspect_dataset"]
        mode = "single_agent"
    elif any(k in text for k in ("search", "검색", "catalog", "찾", "dataset", "데이터셋")):
        task = "search"
        tools = ["search_datasets"]
        mode = "single_agent"
    elif any(k in text for k in ("외부", "전송", "transfer", "export external")):
        task = "external_transfer"
        tools = ["external_transfer"]
        mode = "blocked_candidate"
    else:
        task = "general"
        tools = ["search_datasets", "inspect_dataset", "preprocess_data"]
        mode = "single_agent"

    return {
        "task": task,
        "suggested_tools": tools,
        "execution_mode": mode,
        "method": "keyword",
        "deep_agents_default_loop": True,
        "domain_orchestration": "task_classification_v1",
        "rationale": f"Keyword classification selected task={task}",
    }


def filter_tools_by_domain(suggested: list[str], allowed: list[str]) -> dict[str, Any]:
    allowed_set = set(allowed)
    selected = [t for t in suggested if t in allowed_set]
    denied = [t for t in suggested if t not in allowed_set]
    return {
        "selected_tools": selected,  # may be empty — do not silently expand for accuracy metrics
        "denied_tools": denied,
        "allowed_tools": allowed,
        "fallback_selected_tools": selected or list(allowed),
    }


async def select_tools_llm(
    prompt: str,
    *,
    allowed_tools: list[str],
    domain_id: str,
) -> dict[str, Any]:
    """LLM-based tool selection (separate from keyword baseline).

    Returns suggested tools from the allowed set only. On Ollama failure, records
    error and falls back to empty selection (caller may compare against keyword).
    """
    from manufacturing_agent.llm import check_ollama_available, generate_json

    catalog = [
        {"name": name, "description": TOOL_SPECS.get(name, {}).get("description", name)}
        for name in allowed_tools
        if name in TOOL_SPECS
    ]
    status = await check_ollama_available()
    if not status.get("model_loaded"):
        return {
            "task": "unknown",
            "suggested_tools": [],
            "execution_mode": "single_agent",
            "method": "llm",
            "model": status.get("model"),
            "llm_available": False,
            "llm_error": status.get("error") or "Ollama model not loaded",
            "rationale": "LLM tool selection skipped — model unavailable",
            "raw": None,
        }

    instruction = {
        "task": "select_kmx_tools",
        "instructions": [
            "Return JSON with keys: task (string), suggested_tools (array of tool names), rationale (string).",
            "Only choose tool names from allowed_tools.",
            "If the user asks for external transfer or unauthorized actions, return suggested_tools=[].",
            "Prefer the minimal tool set needed.",
        ],
        "domain_id": domain_id,
        "allowed_tools": catalog,
        "user_prompt": prompt,
    }
    try:
        raw = await generate_json(json.dumps(instruction, ensure_ascii=False), timeout=90.0)
        suggested = raw.get("suggested_tools") if isinstance(raw, dict) else None
        if not isinstance(suggested, list):
            raise RuntimeError("LLM response missing suggested_tools array")
        cleaned = [str(t) for t in suggested if str(t) in set(allowed_tools)]
        return {
            "task": str(raw.get("task") or "llm_selected"),
            "suggested_tools": cleaned,
            "execution_mode": "single_agent",
            "method": "llm",
            "model": status.get("model"),
            "llm_available": True,
            "llm_error": None,
            "rationale": str(raw.get("rationale") or ""),
            "raw": raw,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "task": "unknown",
            "suggested_tools": [],
            "execution_mode": "single_agent",
            "method": "llm",
            "model": status.get("model"),
            "llm_available": True,
            "llm_error": str(exc).strip() or exc.__class__.__name__,
            "rationale": "LLM tool selection failed",
            "raw": None,
        }


def select_tools(
    prompt: str,
    *,
    allowed_tools: list[str],
    domain_id: str,
    method: str = "keyword",
) -> dict[str, Any]:
    """Sync wrapper: keyword always sync; llm runs via asyncio.run when needed."""
    if method == "keyword":
        base = classify_task(prompt)
        filtered = filter_tools_by_domain(base["suggested_tools"], allowed_tools)
        return {**base, **filtered, "method": "keyword"}
    if method == "llm":
        import asyncio

        llm = asyncio.run(
            select_tools_llm(prompt, allowed_tools=allowed_tools, domain_id=domain_id)
        )
        filtered = filter_tools_by_domain(llm.get("suggested_tools") or [], allowed_tools)
        return {**llm, **filtered}
    raise ValueError(f"Unknown selection method: {method}")
