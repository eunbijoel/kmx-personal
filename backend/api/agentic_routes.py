from __future__ import annotations

import uuid
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from kmx_agent.bridge import KmxDeepAgentsBridge
from kmx_agent.domain.profiles import get_domain_profile, list_domain_profiles
from kmx_agent.orchestration import classify_task, filter_tools_by_domain
from kmx_agent.policy import evaluate_tool_policy
from kmx_agent.store import list_runs, load_run, save_run
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.registry import list_tool_registry
from kmx_agent.tools.search_datasets import search_datasets
from manufacturing_agent.schemas import utc_now

router = APIRouter(prefix="/ui/api/agentic", tags=["agentic-layer"])


class RunRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    domain_id: str = "general_manufacturing"
    model: str | None = None
    auto_approve: bool = True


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
    classification = classify_task(payload.prompt)
    selection = filter_tools_by_domain(
        classification["suggested_tools"],
        list(profile.get("allowed_tools") or []),
    )
    policies = [
        evaluate_tool_policy(name, domain_rules=profile.get("approval_rules") or {})
        for name in selection["selected_tools"]
    ]
    return JSONResponse(
        {
            "domain": profile,
            "classification": classification,
            "tool_selection": selection,
            "policies": policies,
            "runtime": "deepagents-code create_cli_agent (single agent + tools)",
            "orchestration_note": (
                "Deep Agents provides the tool loop; KMX adds domain task classification "
                "and allow-list filtering before/around the run."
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
        result = inspect_dataset(str(payload.args.get("path_or_name") or payload.args.get("path") or ""))
    elif payload.tool == "preprocess_data":
        result = preprocess_data(str(payload.args.get("path_or_name") or payload.args.get("path") or ""))
    else:
        return JSONResponse({"detail": f"Unknown tool {payload.tool}"}, status_code=400)
    return JSONResponse({"policy": policy, "result": result})


@router.post("/runs")
async def create_run(payload: RunRequest) -> JSONResponse:
    try:
        profile = get_domain_profile(payload.domain_id)
        classification = classify_task(payload.prompt)
        selection = filter_tools_by_domain(
            classification["suggested_tools"],
            list(profile.get("allowed_tools") or []),
        )
        bridge = KmxDeepAgentsBridge(
            domain_id=payload.domain_id,
            model=payload.model,
            auto_approve=payload.auto_approve,
        )
        thread_id, events = bridge.run(payload.prompt)
        run_id = f"agentic-{uuid.uuid4().hex[:12]}"
        interrupted = any(e.get("type") == "done" and e.get("data", {}).get("interrupted") for e in events)
        status = "interrupted" if interrupted else "completed"
        if any(e.get("type") == "error" for e in events):
            status = "error"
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
            "classification": classification,
            "tool_selection": selection,
            "events": events,
            "evidence": {
                "engine": "deepagents-code",
                "domain_id": payload.domain_id,
                "domain_version": profile.get("version"),
                "policy_engine": "kmx_local_policy_gateway",
                "kedc_enforced": False,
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
