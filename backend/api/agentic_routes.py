from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from kmx_agent.bridge import KmxDeepAgentsBridge
from kmx_agent.domain.profiles import get_domain_profile, list_domain_profiles
from kmx_agent.evaluation.harness import (
    run_comparative_evaluation,
    run_full_evaluation,
    run_hitl_interrupt_resume,
    run_live_agent_benchmark,
    run_model_tool_probe,
    run_selection_benchmark,
)
from kmx_agent.evaluation.metrics import classify_execution_path, used_fallback_router
from kmx_agent.orchestration import select_tools
from kmx_agent.policy import evaluate_tool_policy
from kmx_agent.store import list_runs, load_run, save_run
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.registry import list_tool_registry
from kmx_agent.tools.rulebook_lookup import rulebook_lookup
from kmx_agent.tools.search_datasets import search_datasets
from manufacturing_agent.schemas import utc_now

router = APIRouter(prefix="/ui/api/agentic", tags=["agentic-layer"])


class RunRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    domain_id: str = "general_manufacturing"
    model: str | None = None
    auto_approve: bool = True
    selection_method: str = Field(default="keyword", description="keyword|llm")


class ToolInvokeRequest(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    domain_id: str = "general_manufacturing"


class ResumeRequest(BaseModel):
    decisions: list[dict[str, Any]] = Field(default_factory=list)


@router.get("/domains")
async def domains() -> JSONResponse:
    return JSONResponse({"items": list_domain_profiles()})


@router.get("/tools")
async def tools(domain_id: str | None = None) -> JSONResponse:
    return JSONResponse({"items": list_tool_registry(domain_id)})


@router.post("/plan")
async def plan(payload: RunRequest) -> JSONResponse:
    profile = get_domain_profile(payload.domain_id)
    allowed = list(profile.get("allowed_tools") or [])
    selection = select_tools(
        payload.prompt,
        allowed_tools=allowed,
        domain_id=payload.domain_id,
        method=payload.selection_method,
    )
    policy_tools = list(selection.get("selected_tools") or []) or list(
        selection.get("suggested_tools") or []
    )
    policies = [
        evaluate_tool_policy(name, domain_rules=profile.get("approval_rules") or {})
        for name in policy_tools
    ]
    return JSONResponse(
        {
            "domain": profile,
            "classification": selection,
            "tool_selection": selection,
            "policies": policies,
            "selection_method": payload.selection_method,
            "runtime": "deepagents-code create_cli_agent (single agent + tools)",
            "orchestration_note": (
                "keyword = deterministic baseline; llm = Ollama tool selection. "
                "Deep Agents provides the tool loop; KMX adds domain filtering/policy."
            ),
        }
    )


@router.post("/tools/invoke")
async def invoke_tool(payload: ToolInvokeRequest) -> JSONResponse:
    profile = get_domain_profile(payload.domain_id)
    allowed = set(profile.get("allowed_tools") or [])
    if payload.tool not in allowed:
        return JSONResponse(
            {"detail": f"Tool {payload.tool} not allowed for domain {payload.domain_id}"},
            status_code=403,
        )
    policy = evaluate_tool_policy(payload.tool, domain_rules=profile.get("approval_rules") or {})
    if not policy["allowed"]:
        return JSONResponse({"detail": "Blocked by local policy gateway", "policy": policy}, status_code=403)

    if payload.tool == "search_datasets":
        result = search_datasets(
            str(payload.args.get("query") or ""),
            domain_keywords=list(profile.get("catalog_keywords") or []),
        )
    elif payload.tool == "inspect_dataset":
        result = inspect_dataset(
            str(payload.args.get("path_or_name") or payload.args.get("path") or ""),
            domain_id=payload.domain_id,
        )
    elif payload.tool == "preprocess_data":
        result = preprocess_data(
            str(payload.args.get("path_or_name") or payload.args.get("path") or ""),
            domain_id=payload.domain_id,
        )
    elif payload.tool == "rulebook_lookup":
        result = rulebook_lookup(
            str(payload.args.get("query") or ""),
            domain_id=payload.domain_id,
            limit=int(payload.args.get("limit") or 5),
        )
    else:
        return JSONResponse({"detail": f"Unknown tool {payload.tool}"}, status_code=400)
    return JSONResponse({"policy": policy, "result": result})


@router.post("/runs")
async def create_run(payload: RunRequest) -> JSONResponse:
    try:
        profile = get_domain_profile(payload.domain_id)
        allowed = list(profile.get("allowed_tools") or [])
        selection = select_tools(
            payload.prompt,
            allowed_tools=allowed,
            domain_id=payload.domain_id,
            method=payload.selection_method,
        )
        # Block clearly unauthorized suggestions before invoking the agent loop.
        for tool in selection.get("suggested_tools") or []:
            pol = evaluate_tool_policy(tool, domain_rules=profile.get("approval_rules") or {})
            if not pol["allowed"]:
                run_id = f"agentic-{uuid.uuid4().hex[:12]}"
                run = {
                    "run_id": run_id,
                    "thread_id": None,
                    "domain_id": payload.domain_id,
                    "domain_version": profile.get("version"),
                    "prompt": payload.prompt,
                    "model": payload.model,
                    "status": "blocked_by_policy",
                    "created_at": utc_now(),
                    "updated_at": utc_now(),
                    "classification": selection,
                    "tool_selection": selection,
                    "events": [
                        {
                            "type": "error",
                            "data": {"message": f"Blocked by local policy gateway: {tool}"},
                        }
                    ],
                    "evidence": {
                        "engine": "kmx_local_policy_gateway",
                        "kedc_enforced": False,
                        "blocked_tool": tool,
                        "policy": pol,
                    },
                }
                save_run(run)
                return JSONResponse(run, status_code=403)

        bridge = KmxDeepAgentsBridge(
            domain_id=payload.domain_id,
            model=payload.model,
            auto_approve=payload.auto_approve,
        )
        thread_id, events = bridge.run(payload.prompt)
        run_id = f"agentic-{uuid.uuid4().hex[:12]}"
        interrupted = any(e.get("type") == "done" and e.get("data", {}).get("interrupted") for e in events)
        path = classify_execution_path(events)
        if interrupted:
            status = "interrupted"
        elif path == "fallback":
            status = "completed_via_fallback"
        elif path == "native_failed":
            status = "error"
        elif any(e.get("type") == "error" for e in events) and not used_fallback_router(events):
            status = "error"
        else:
            status = "completed"
        run = {
            "run_id": run_id,
            "thread_id": thread_id,
            "domain_id": payload.domain_id,
            "domain_version": profile.get("version"),
            "prompt": payload.prompt,
            "model": bridge.model,
            "status": status,
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "classification": selection,
            "tool_selection": selection,
            "events": events,
            "evidence": {
                "engine": "deepagents-code" if path == "native" else (
                    "kmx_fallback_tool_router" if path == "fallback" else "deepagents-code"
                ),
                "execution_path": path,
                "native_tool_calling": path == "native",
                "used_fallback": path == "fallback",
                "domain_id": payload.domain_id,
                "domain_version": profile.get("version"),
                "policy_engine": "kmx_local_policy_gateway",
                "kedc_enforced": False,
                "selection_method": payload.selection_method,
                "event_count": len(events),
            },
        }
        save_run(run)
        return JSONResponse(run)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"detail": str(exc)}, status_code=400)


@router.get("/runs")
async def runs() -> JSONResponse:
    return JSONResponse({"count": len(list_runs()), "items": list_runs()})


@router.get("/runs/{run_id}")
async def get_run(run_id: str) -> JSONResponse:
    try:
        return JSONResponse(load_run(run_id))
    except FileNotFoundError:
        return JSONResponse({"detail": "run not found"}, status_code=404)


class EvalRequest(BaseModel):
    include_live: bool = True
    mode: str = Field(
        default="full",
        description="selection|live|hitl|probe|compare|full",
    )


@router.post("/eval/run")
async def eval_run(payload: EvalRequest) -> JSONResponse:
    """Run evaluation harness. Live modes call Ollama/Deep Agents and may be slow."""
    try:
        if payload.mode == "selection":
            report = {"selection": run_selection_benchmark(), "live": None, "hitl": None}
        elif payload.mode == "live":
            report = {
                "selection": None,
                "live": run_live_agent_benchmark(task_ids=["T2_inspect_bms", "T5_unauthorized"]),
                "hitl": None,
            }
        elif payload.mode == "hitl":
            report = {"selection": None, "live": None, "hitl": run_hitl_interrupt_resume()}
        elif payload.mode == "probe":
            report = {"probe": run_model_tool_probe()}
        elif payload.mode == "compare":
            report = run_comparative_evaluation()
        else:
            report = run_full_evaluation(include_live=payload.include_live)
        return JSONResponse(report)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"detail": str(exc)}, status_code=400)


@router.post("/runs/{run_id}/resume")
async def resume_run(run_id: str, payload: ResumeRequest) -> JSONResponse:
    try:
        run = load_run(run_id)
        bridge = KmxDeepAgentsBridge(domain_id=run.get("domain_id") or "general_manufacturing")
        events = bridge.resume(run["thread_id"], payload.decisions)
        run["events"] = list(run.get("events") or []) + events
        run["status"] = "completed"
        if any(e.get("type") == "done" and e.get("data", {}).get("interrupted") for e in events):
            run["status"] = "interrupted"
        if any(e.get("type") == "error" for e in events):
            run["status"] = "error"
        save_run(run)
        return JSONResponse(run)
    except FileNotFoundError:
        return JSONResponse({"detail": "run not found"}, status_code=404)
    except Exception as exc:  # noqa: BLE001
        return JSONResponse({"detail": str(exc)}, status_code=400)
