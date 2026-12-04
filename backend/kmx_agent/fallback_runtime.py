"""Deterministic tool execution fallback when the LLM does not support native tools.

Used when Ollama returns e.g. "does not support tools". Still exercises real KMX
tools, domain allow-lists, policy, and optional HITL approve/reject gates.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from kmx_agent import events as ev
from kmx_agent.domain.adaptation import max_tool_calls
from kmx_agent.domain.profiles import get_domain_profile
from kmx_agent.orchestration import select_tools
from kmx_agent.policy import evaluate_tool_policy
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.rulebook_lookup import rulebook_lookup
from kmx_agent.tools.search_datasets import search_datasets

_FILE_RE = re.compile(
    r"(workbench_[\w.-]+\.(?:json|csv)|semi_ald_chamber\.json|[\w.-]+\.(?:json|csv))",
    re.I,
)


def _infer_path(prompt: str, domain_id: str) -> str:
    match = _FILE_RE.search(prompt or "")
    if match:
        return match.group(1)
    profile = get_domain_profile(domain_id)
    hints = profile.get("sample_hints") or []
    for hint in hints:
        if str(hint).endswith((".json", ".csv")):
            return str(hint)
    return "workbench_bms.json"


def _invoke(tool: str, prompt: str, domain_id: str) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    if tool == "search_datasets":
        return search_datasets(prompt, domain_keywords=list(profile.get("catalog_keywords") or []))
    if tool == "inspect_dataset":
        return inspect_dataset(_infer_path(prompt, domain_id), domain_id=domain_id)
    if tool == "preprocess_data":
        return preprocess_data(_infer_path(prompt, domain_id), domain_id=domain_id)
    if tool == "rulebook_lookup":
        return rulebook_lookup(prompt, domain_id=domain_id)
    return {
        "tool": tool,
        "ok": False,
        "error": f"Unsupported fallback tool: {tool}",
        "data": {},
        "read_only": True,
        "requires_approval": False,
        "used_data": [],
        "used_models": [],
        "elapsed_ms": 0,
    }


def plan_fallback_actions(
    prompt: str,
    *,
    domain_id: str,
    selection_method: str = "keyword",
) -> dict[str, Any]:
    profile = get_domain_profile(domain_id)
    allowed = list(profile.get("allowed_tools") or [])
    selection = select_tools(
        prompt,
        allowed_tools=allowed,
        domain_id=domain_id,
        method=selection_method,
    )
    tools = list(selection.get("selected_tools") or selection.get("fallback_selected_tools") or [])
    if not tools and selection.get("task") != "external_transfer":
        tools = list(selection.get("fallback_selected_tools") or allowed[:1])

    limit = max_tool_calls(domain_id)
    tools = tools[:limit]

    actions = []
    blocked = []
    for name in tools:
        pol = evaluate_tool_policy(name, domain_rules=profile.get("approval_rules") or {})
        if not pol["allowed"]:
            blocked.append({"tool": name, "policy": pol})
            continue
        args: dict[str, Any] = {}
        if name in {"inspect_dataset", "preprocess_data"}:
            args["path_or_name"] = _infer_path(prompt, domain_id)
        elif name == "rulebook_lookup":
            args["query"] = prompt
        else:
            args["query"] = prompt
        actions.append(
            {
                "name": name,
                "args": args,
                "description": f"Run KMX tool `{name}`",
                "policy": pol,
            }
        )
    return {
        "selection": selection,
        "actions": actions,
        "blocked": blocked,
        "engine": "kmx_fallback_tool_router",
        "execution_path": "fallback",
        "reason": "LLM/native Deep Agents tool-calling unavailable or disabled",
    }


def run_fallback(
    prompt: str,
    *,
    domain_id: str,
    auto_approve: bool = True,
    selection_method: str = "keyword",
    pending_actions: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Execute planned tools. If auto_approve is False and actions pending, emit interrupt."""
    thread_id = f"fallback-{uuid.uuid4().hex[:12]}"
    events: list[dict[str, Any]] = [
        ev.status(
            f"Fallback tool router domain={domain_id} (native tools unsupported by model)"
        ).to_dict(),
        ev.trace("execution_path", "fallback", engine="kmx_fallback_tool_router").to_dict(),
    ]
    plan = plan_fallback_actions(prompt, domain_id=domain_id, selection_method=selection_method)
    events.append(ev.trace("fallback_plan", json.dumps(plan["selection"], ensure_ascii=False)[:1000]).to_dict())

    for blocked in plan["blocked"]:
        events.append(
            ev.error(f"Blocked by local policy gateway: {blocked['tool']}").to_dict()
        )
        return thread_id, events + [ev.done(interrupted=False).to_dict()], plan

    actions = pending_actions if pending_actions is not None else plan["actions"]
    # Enforce domain max_tool_calls even on resume.
    actions = actions[: max_tool_calls(domain_id)]
    if not actions:
        events.append(ev.assistant_end("No allowed tools selected for this request.").to_dict())
        events.append(ev.done(interrupted=False).to_dict())
        return thread_id, events, plan

    # HITL only when caller disabled auto_approve (approval_required still recorded on actions).
    if (not auto_approve) and pending_actions is None:
        events.append(
            ev.interrupt(
                [{"name": a["name"], "args": a["args"], "description": a["description"]} for a in actions],
                thread_id=thread_id,
            ).to_dict()
        )
        events.append(ev.done(interrupted=True).to_dict())
        plan["pending_actions"] = actions
        return thread_id, events, plan

    for action in actions:
        call_id = uuid.uuid4().hex[:8]
        events.append(ev.tool_call(action["name"], action["args"], call_id=call_id).to_dict())
        result = _invoke(action["name"], prompt, domain_id)
        events.append(
            ev.tool_result(
                action["name"],
                json.dumps(result, ensure_ascii=False, default=str)[:12000],
                call_id=call_id,
                ok=bool(result.get("ok")),
                artifact=result if isinstance(result, dict) else {},
            ).to_dict()
        )
    events.append(ev.assistant_end("Fallback tool router finished executing selected KMX tools.").to_dict())
    events.append(ev.done(interrupted=False).to_dict())
    return thread_id, events, plan
