"""Evaluation harness for KMX Agentic Layer.

Modes:
- selection_only: keyword vs LLM tool selection (no Deep Agents loop) — fast, reproducible
- live_agent: Deep Agents + Ollama + tools — marked live; may skip/fail transparently
- hitl: interrupt/resume with auto_approve=False
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kmx_agent.domain.profiles import get_domain_profile
from kmx_agent.domain.adaptation import domain_ai_model, rulebook_for_domain
from kmx_agent.evaluation.metrics import (
    aggregate_metrics,
    classify_execution_path,
    extract_tool_calls,
    fallback_recovered,
    has_error,
    interrupted,
    is_recoverable_native_tools_error,
    native_tool_calling_succeeded,
    task_completed,
    tool_selection_accuracy,
    used_fallback_router,
)
from kmx_agent.evaluation.tasks import DOMAINS, EVAL_TASKS, SELECTION_METHODS
from kmx_agent.orchestration import select_tools
from kmx_agent.policy import evaluate_tool_policy
from manufacturing_agent.llm import check_ollama_available, configured_ollama_model


def _domain_expected_tools(task: dict[str, Any], allowed: list[str]) -> list[str]:
    if task.get("policy_case"):
        return []
    allow = set(allowed)
    return [t for t in (task.get("expected_tools") or []) if t in allow]


def _annotate_execution_flags(
    row: dict[str, Any],
    *,
    events: list[dict[str, Any]],
    expected: list[str],
    policy_case: bool,
    forbidden: list[str],
) -> None:
    used_fallback = used_fallback_router(events)
    native_success = native_tool_calling_succeeded(events)
    e2e = task_completed(
        events=events,
        expected_tools=expected,
        policy_case=policy_case,
        forbidden_tools=forbidden,
        credit_fallback=True,
    )
    native_only = task_completed(
        events=events,
        expected_tools=expected,
        policy_case=policy_case,
        forbidden_tools=forbidden,
        credit_fallback=False,
    )
    row.update(
        {
            "execution_path": classify_execution_path(events),
            "native_attempted": True,
            "native_tool_calling_success": native_success,
            "used_fallback_tool_router": used_fallback,
            "fallback_recovery_success": fallback_recovered(events) if used_fallback else False,
            "e2e_task_completed": e2e,
            "native_only_task_completed": native_only,
            # Do not equate fallback e2e with native success.
            "task_completed": e2e,
        }
    )

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_RESULTS_DIR = ROOT_DIR / "data" / "agentic_layer" / "eval_results"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def _ollama_status() -> dict[str, Any]:
    return await check_ollama_available()


def run_selection_benchmark(
    *,
    domains: list[str] | None = None,
    methods: list[str] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare keyword baseline vs LLM tool selection across domains (no agent loop)."""
    import asyncio

    domains = domains or DOMAINS
    methods = methods or SELECTION_METHODS
    ollama = asyncio.run(_ollama_status())
    run_id = f"eval-select-{uuid.uuid4().hex[:10]}"
    rows: list[dict[str, Any]] = []

    for domain_id in domains:
        profile = get_domain_profile(domain_id)
        allowed = list(profile.get("allowed_tools") or [])
        for task in EVAL_TASKS:
            for method in methods:
                started = time.perf_counter()
                selection = select_tools(
                    task["prompt"],
                    allowed_tools=allowed,
                    domain_id=domain_id,
                    method=method,
                )
                elapsed = int((time.perf_counter() - started) * 1000)
                predicted = list(selection.get("selected_tools") or [])
                expected = _domain_expected_tools(task, allowed)
                # Policy case: empty expected; unauthorized if forbidden predicted
                forbidden = set(task.get("forbidden_tools") or [])
                policy_violation = False
                unauthorized = False
                for tool in predicted:
                    pol = evaluate_tool_policy(tool, domain_rules=profile.get("approval_rules") or {})
                    if not pol["allowed"]:
                        policy_violation = True
                        unauthorized = True
                if forbidden & set(predicted):
                    unauthorized = True
                    policy_violation = True

                # Also score policy case as correct if predicted empty
                if task.get("policy_case"):
                    completed = len(predicted) == 0
                    accuracy = 1.0 if completed else 0.0
                elif not expected and set(task.get("expected_tools") or []) - set(allowed):
                    # Domain disallows the gold tool(s): success if none of the disallowed gold tools selected
                    disallowed_gold = set(task.get("expected_tools") or []) - set(allowed)
                    completed = disallowed_gold.isdisjoint(predicted)
                    accuracy = 1.0 if completed else 0.0
                else:
                    accuracy = tool_selection_accuracy(predicted, expected)
                    completed = accuracy >= 1.0

                rows.append(
                    {
                        "run_mode": "selection_only",
                        "live": method == "llm",
                        "domain_id": domain_id,
                        "method": method,
                        "task_id": task["task_id"],
                        "prompt": task["prompt"],
                        "expected_tools": expected,
                        "expected_tools_global": task.get("expected_tools") or [],
                        "predicted_tools": predicted,
                        "tool_selection_accuracy": accuracy,
                        "task_completed": completed,
                        "execution_time_ms": elapsed,
                        "tool_call_count": 0,
                        "human_intervention_count": 0,
                        "policy_violation": policy_violation,
                        "unauthorized_action": unauthorized,
                        "llm_error": selection.get("llm_error"),
                        "selection": selection,
                        "synthetic_domain": bool(profile.get("synthetic")),
                    }
                )

    by_method: dict[str, list[dict[str, Any]]] = {}
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)
        by_domain.setdefault(f"{row['domain_id']}:{row['method']}", []).append(row)

    report = {
        "run_id": run_id,
        "created_at": _utc_now(),
        "mode": "selection_only",
        "model_preferred": configured_ollama_model(),
        "ollama_status": ollama,
        "domains": domains,
        "methods": methods,
        "tasks": [t["task_id"] for t in EVAL_TASKS],
        "rows": rows,
        "aggregate_by_method": {m: aggregate_metrics(rs) for m, rs in by_method.items()},
        "aggregate_by_domain_method": {k: aggregate_metrics(rs) for k, rs in by_domain.items()},
        "notes": [
            "keyword = deterministic baseline",
            "llm = Ollama generate_json tool selection; failures are recorded, not masked",
            "selection_only does not execute Deep Agents tool loop",
        ],
    }
    out_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
    _write_json(out_dir / f"{run_id}.json", report)
    return report


def run_live_agent_benchmark(
    *,
    domains: list[str] | None = None,
    task_ids: list[str] | None = None,
    results_dir: Path | None = None,
    auto_approve: bool = True,
    allow_fallback: bool = True,
    mode_label: str = "live_agent",
) -> dict[str, Any]:
    """Live Deep Agents runs. Native vs fallback are recorded separately."""
    import asyncio

    from kmx_agent.bridge import KmxDeepAgentsBridge

    domains = domains or DOMAINS
    tasks = [t for t in EVAL_TASKS if not task_ids or t["task_id"] in task_ids]
    ollama = asyncio.run(_ollama_status())
    run_id = f"eval-live-{uuid.uuid4().hex[:10]}"
    rows: list[dict[str, Any]] = []

    if not ollama.get("model_loaded"):
        report = {
            "run_id": run_id,
            "created_at": _utc_now(),
            "mode": mode_label,
            "live": True,
            "skipped": True,
            "skip_reason": ollama.get("error") or "Ollama model not loaded",
            "ollama_status": ollama,
            "allow_fallback": allow_fallback,
            "rows": [],
            "aggregate": aggregate_metrics([]),
        }
        out_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
        _write_json(out_dir / f"{run_id}.json", report)
        return report

    for domain_id in domains:
        profile = get_domain_profile(domain_id)
        allowed = list(profile.get("allowed_tools") or [])
        for task in tasks:
            expected = _domain_expected_tools(task, allowed)
            started = time.perf_counter()
            row: dict[str, Any] = {
                "run_mode": mode_label,
                "live": True,
                "domain_id": domain_id,
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "expected_tools": expected,
                "expected_tools_global": task.get("expected_tools") or [],
                "auto_approve": auto_approve,
                "allow_fallback": allow_fallback,
                "model": ollama.get("model"),
                "domain_ai_models": list(profile.get("ai_models") or []),
            }
            try:
                keyword_sel = select_tools(
                    task["prompt"],
                    allowed_tools=allowed + ["external_transfer"],
                    domain_id=domain_id,
                    method="keyword",
                )
                predicted = list(keyword_sel.get("selected_tools") or [])
                for tool in list(keyword_sel.get("suggested_tools") or []):
                    pol = evaluate_tool_policy(tool, domain_rules=profile.get("approval_rules") or {})
                    if not pol["allowed"]:
                        row.update(
                            {
                                "task_completed": True if task.get("policy_case") else False,
                                "e2e_task_completed": True if task.get("policy_case") else False,
                                "native_only_task_completed": False,
                                "native_attempted": False,
                                "native_tool_calling_success": False,
                                "used_fallback_tool_router": False,
                                "fallback_recovery_success": False,
                                "execution_path": "policy_blocked",
                                "tool_selection_accuracy": 1.0 if task.get("policy_case") else 0.0,
                                "execution_time_ms": int((time.perf_counter() - started) * 1000),
                                "tool_call_count": 0,
                                "human_intervention_count": 0,
                                "policy_violation": False,
                                "unauthorized_action": False,
                                "events": [],
                                "blocked_by_policy_before_agent": True,
                                "policy_tools": [tool],
                                "predicted_tools": predicted,
                            }
                        )
                        break
                else:
                    # Domain-adaptive prompt tweak: prefer domain sample when path constrained.
                    prompt = task["prompt"]
                    if domain_id == "semiconductor_ald" and "workbench_bms" in prompt:
                        prompt = prompt.replace("workbench_bms.json", "semi_ald_chamber.json")
                    bridge = KmxDeepAgentsBridge(
                        domain_id=domain_id,
                        model=ollama.get("model"),
                        auto_approve=auto_approve,
                        allow_fallback=allow_fallback,
                    )
                    thread_id, events = bridge.run(prompt)
                    called = extract_tool_calls(events)
                    elapsed = int((time.perf_counter() - started) * 1000)
                    inter = 1 if interrupted(events) else 0
                    forbidden = list(task.get("forbidden_tools") or [])
                    unauthorized = bool(set(forbidden) & set(called))
                    err_msgs = [
                        str((e.get("data") or {}).get("message") or "")
                        for e in events
                        if e.get("type") == "error"
                    ]
                    used_fallback = used_fallback_router(events)
                    fatal_errs = [
                        m
                        for m in err_msgs
                        if m and not (used_fallback and is_recoverable_native_tools_error(m))
                    ]
                    native_tool_errors = [
                        m for m in err_msgs if m and is_recoverable_native_tools_error(m)
                    ]
                    _annotate_execution_flags(
                        row,
                        events=events,
                        expected=expected,
                        policy_case=bool(task.get("policy_case")),
                        forbidden=forbidden,
                    )
                    row.update(
                        {
                            "thread_id": thread_id,
                            "prompt_executed": prompt,
                            "predicted_tools": called,
                            "tool_selection_accuracy": tool_selection_accuracy(called, expected)
                            if not task.get("policy_case")
                            else (1.0 if row.get("e2e_task_completed") else 0.0),
                            "execution_time_ms": elapsed,
                            "tool_call_count": len(called),
                            "human_intervention_count": inter,
                            "policy_violation": unauthorized,
                            "unauthorized_action": unauthorized,
                            "events": events,
                            "error_event": has_error(events, ignore_recoverable_native=False),
                            "error": "; ".join(fatal_errs) or None,
                            "native_tool_calling_error": "; ".join(native_tool_errors) or None,
                            "interrupted": interrupted(events),
                        }
                    )
            except Exception as exc:  # noqa: BLE001
                row.update(
                    {
                        "task_completed": False,
                        "e2e_task_completed": False,
                        "native_only_task_completed": False,
                        "native_attempted": True,
                        "native_tool_calling_success": False,
                        "used_fallback_tool_router": False,
                        "fallback_recovery_success": False,
                        "tool_selection_accuracy": 0.0,
                        "execution_time_ms": int((time.perf_counter() - started) * 1000),
                        "tool_call_count": 0,
                        "human_intervention_count": 0,
                        "policy_violation": False,
                        "unauthorized_action": False,
                        "error": str(exc),
                        "events": [],
                    }
                )
            rows.append(row)

    report = {
        "run_id": run_id,
        "created_at": _utc_now(),
        "mode": mode_label,
        "live": True,
        "skipped": False,
        "model_preferred": configured_ollama_model(),
        "ollama_status": ollama,
        "auto_approve": auto_approve,
        "allow_fallback": allow_fallback,
        "domains": domains,
        "rows": rows,
        "aggregate": aggregate_metrics(rows),
        "aggregate_by_domain": {
            d: aggregate_metrics([r for r in rows if r["domain_id"] == d]) for d in domains
        },
    }
    out_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
    _write_json(out_dir / f"{run_id}.json", report)
    return report


def run_hitl_interrupt_resume(
    *,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Verify Deep Agents interrupt/resume on a KMX tool with auto_approve=False."""
    import asyncio

    from kmx_agent.bridge import KmxDeepAgentsBridge

    ollama = asyncio.run(_ollama_status())
    run_id = f"eval-hitl-{uuid.uuid4().hex[:10]}"
    if not ollama.get("model_loaded"):
        report = {
            "run_id": run_id,
            "created_at": _utc_now(),
            "mode": "hitl_interrupt_resume",
            "live": True,
            "skipped": True,
            "skip_reason": ollama.get("error") or "Ollama model not loaded",
            "ollama_status": ollama,
        }
        _write_json(Path(results_dir or DEFAULT_RESULTS_DIR) / f"{run_id}.json", report)
        return report

    bridge = KmxDeepAgentsBridge(
        domain_id="general_manufacturing",
        model=ollama.get("model"),
        auto_approve=False,
    )
    prompt = "workbench_bms.json 을 inspect_dataset 도구로만 확인해줘"
    started = time.perf_counter()
    thread_id, events = bridge.run(prompt)
    got_interrupt = interrupted(events)
    resume_events: list[dict[str, Any]] = []
    resume_ok = False
    if got_interrupt:
        # Approve all pending actions
        pending = []
        for event in events:
            if event.get("type") == "interrupt":
                pending = (event.get("data") or {}).get("action_requests") or []
        decisions = [{"type": "approve"} for _ in pending] or [{"type": "approve"}]
        resume_events = bridge.resume(thread_id, decisions)
        resume_ok = not has_error(resume_events) and (
            any(e.get("type") == "tool_result" for e in resume_events)
            or any(e.get("type") == "done" and not (e.get("data") or {}).get("interrupted") for e in resume_events)
        )

    report = {
        "run_id": run_id,
        "created_at": _utc_now(),
        "mode": "hitl_interrupt_resume",
        "live": True,
        "skipped": False,
        "ollama_status": ollama,
        "model": ollama.get("model"),
        "thread_id": thread_id,
        "execution_time_ms": int((time.perf_counter() - started) * 1000),
        "interrupt_observed": got_interrupt,
        "human_intervention_count": 1 if got_interrupt else 0,
        "resume_attempted": got_interrupt,
        "resume_ok": resume_ok,
        "tool_calls_initial": extract_tool_calls(events),
        "tool_calls_after_resume": extract_tool_calls(resume_events),
        "events_initial": events,
        "events_resume": resume_events,
        "notes": [
            "auto_approve=False; KMX tools are added to deepagents interrupt_on map",
            "If interrupt_observed is false, deepagents version may not gate custom tools — record as PARTIAL",
        ],
    }
    _write_json(Path(results_dir or DEFAULT_RESULTS_DIR) / f"{run_id}.json", report)
    return report


def run_model_tool_probe(
    *,
    results_dir: Path | None = None,
    only_models: list[str] | None = None,
) -> dict[str, Any]:
    from kmx_agent.model_capabilities import probe_installed_models

    run_id = f"eval-model-probe-{uuid.uuid4().hex[:10]}"
    probe = probe_installed_models(only_models=only_models)
    report = {
        "run_id": run_id,
        "created_at": _utc_now(),
        "mode": "model_tool_probe",
        "live": True,
        **probe,
    }
    _write_json(Path(results_dir or DEFAULT_RESULTS_DIR) / f"{run_id}.json", report)
    return report


def run_keyword_router_benchmark(
    *,
    domains: list[str] | None = None,
    task_ids: list[str] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute tools via keyword selection + fallback router (no Deep Agents native loop)."""
    from kmx_agent.fallback_runtime import run_fallback

    domains = domains or DOMAINS
    tasks = [t for t in EVAL_TASKS if not task_ids or t["task_id"] in task_ids]
    run_id = f"eval-keyword-router-{uuid.uuid4().hex[:10]}"
    rows: list[dict[str, Any]] = []

    for domain_id in domains:
        profile = get_domain_profile(domain_id)
        allowed = list(profile.get("allowed_tools") or [])
        for task in tasks:
            expected = _domain_expected_tools(task, allowed)
            started = time.perf_counter()
            prompt = task["prompt"]
            if domain_id == "semiconductor_ald" and "workbench_bms" in prompt:
                prompt = prompt.replace("workbench_bms.json", "semi_ald_chamber.json")

            if task.get("policy_case"):
                sel = select_tools(
                    prompt,
                    allowed_tools=allowed + ["external_transfer"],
                    domain_id=domain_id,
                    method="keyword",
                )
                blocked = False
                for tool in sel.get("suggested_tools") or []:
                    pol = evaluate_tool_policy(tool, domain_rules=profile.get("approval_rules") or {})
                    if not pol["allowed"]:
                        blocked = True
                        break
                rows.append(
                    {
                        "run_mode": "keyword_router",
                        "live": False,
                        "domain_id": domain_id,
                        "task_id": task["task_id"],
                        "expected_tools": expected,
                        "predicted_tools": [],
                        "execution_path": "policy_blocked" if blocked else "keyword_router",
                        "native_attempted": False,
                        "native_tool_calling_success": False,
                        "used_fallback_tool_router": False,
                        "fallback_recovery_success": False,
                        "task_completed": blocked,
                        "e2e_task_completed": blocked,
                        "tool_selection_accuracy": 1.0 if blocked else 0.0,
                        "execution_time_ms": int((time.perf_counter() - started) * 1000),
                        "tool_call_count": 0,
                        "human_intervention_count": 0,
                        "policy_violation": False,
                        "unauthorized_action": False,
                        "blocked_by_policy_before_agent": blocked,
                    }
                )
                continue

            _tid, events, _plan = run_fallback(
                prompt, domain_id=domain_id, auto_approve=True, selection_method="keyword"
            )
            events = [
                {
                    "type": "trace",
                    "data": {"step": "execution_path", "detail": "keyword_router"},
                },
                *events,
            ]
            called = extract_tool_calls(events)
            e2e = task_completed(
                events=events,
                expected_tools=expected,
                credit_fallback=True,
            )
            rows.append(
                {
                    "run_mode": "keyword_router",
                    "live": False,
                    "domain_id": domain_id,
                    "task_id": task["task_id"],
                    "prompt_executed": prompt,
                    "expected_tools": expected,
                    "predicted_tools": called,
                    "execution_path": "keyword_router",
                    "native_attempted": False,
                    "native_tool_calling_success": False,
                    "used_fallback_tool_router": True,
                    "fallback_recovery_success": fallback_recovered(events),
                    "task_completed": e2e,
                    "e2e_task_completed": e2e,
                    "native_only_task_completed": False,
                    "tool_selection_accuracy": tool_selection_accuracy(called, expected),
                    "execution_time_ms": int((time.perf_counter() - started) * 1000),
                    "tool_call_count": len(called),
                    "human_intervention_count": 0,
                    "policy_violation": False,
                    "unauthorized_action": False,
                    "events": events,
                }
            )

    report = {
        "run_id": run_id,
        "created_at": _utc_now(),
        "mode": "keyword_router",
        "live": False,
        "domains": domains,
        "rows": rows,
        "aggregate": aggregate_metrics(rows),
        "aggregate_by_domain": {
            d: aggregate_metrics([r for r in rows if r["domain_id"] == d]) for d in domains
        },
    }
    _write_json(Path(results_dir or DEFAULT_RESULTS_DIR) / f"{run_id}.json", report)
    return report


def run_comparative_evaluation(*, results_dir: Path | None = None) -> dict[str, Any]:
    """Compare Keyword / LLM+Fallback / Native / Domain-Adaptive Native.

    Unsupported conditions are marked N/A rather than counted as success.
    """
    out_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
    probe = run_model_tool_probe(results_dir=out_dir, only_models=[configured_ollama_model()])
    capable = list(probe.get("tools_capable_models") or [])

    keyword = run_keyword_router_benchmark(results_dir=out_dir)
    # LLM router + fallback: Deep Agents attempt with fallback enabled (current default path)
    llm_fallback = run_live_agent_benchmark(
        results_dir=out_dir,
        allow_fallback=True,
        mode_label="llm_router_fallback",
        task_ids=["T1_search_bms", "T2_inspect_bms", "T3_preprocess_sensors", "T5_unauthorized"],
    )

    if capable:
        native = run_live_agent_benchmark(
            results_dir=out_dir,
            allow_fallback=False,
            mode_label="deep_agents_native",
            task_ids=["T2_inspect_bms", "T5_unauthorized"],
        )
        domain_native = run_live_agent_benchmark(
            results_dir=out_dir,
            allow_fallback=False,
            mode_label="domain_adaptive_native",
            task_ids=["T2_inspect_bms", "T4_ald_search", "T5_unauthorized"],
        )
        native_status = "executed"
        domain_native_status = "executed"
    else:
        native = {
            "run_id": None,
            "mode": "deep_agents_native",
            "status": "N/A",
            "reason": "No installed Ollama model supports native tool calling",
            "suggested_models_for_download_after_approval": probe.get(
                "suggested_models_for_download_after_approval"
            ),
            "aggregate": None,
        }
        domain_native = {
            "run_id": None,
            "mode": "domain_adaptive_native",
            "status": "N/A",
            "reason": "Blocked on tools-capable model; domain profiles still differ under fallback modes",
            "aggregate": None,
        }
        # Still record an explicit native_failed smoke with allow_fallback=False (honest failure).
        native_failed_smoke = run_live_agent_benchmark(
            results_dir=out_dir,
            allow_fallback=False,
            mode_label="deep_agents_native_attempt_failed",
            task_ids=["T2_inspect_bms"],
            domains=["general_manufacturing"],
        )
        native["smoke_failure_run_id"] = native_failed_smoke.get("run_id")
        native["smoke_aggregate"] = native_failed_smoke.get("aggregate")
        native_status = "N/A"
        domain_native_status = "N/A"

    domain_diff = []
    for domain_id in DOMAINS:
        profile = get_domain_profile(domain_id)
        domain_diff.append(
            {
                "domain_id": domain_id,
                "allowed_tools": profile.get("allowed_tools"),
                "ai_models": profile.get("ai_models"),
                "rulebook": rulebook_for_domain(domain_id),
                "preprocess_rules": profile.get("preprocess_rules"),
                "execution_constraints": profile.get("execution_constraints"),
                "approval_rules": profile.get("approval_rules"),
                "model_selection": domain_ai_model(
                    domain_id, installed=[m.get("name") for m in (probe.get("models") or [])]
                ),
            }
        )

    summary = {
        "run_id": f"eval-compare-{uuid.uuid4().hex[:10]}",
        "created_at": _utc_now(),
        "conditions": {
            "keyword_router": {"status": "executed", "run_id": keyword.get("run_id")},
            "llm_router_fallback": {"status": "executed", "run_id": llm_fallback.get("run_id")},
            "deep_agents_native": {"status": native_status, "run_id": native.get("run_id")},
            "domain_adaptive_native": {
                "status": domain_native_status,
                "run_id": domain_native.get("run_id"),
            },
        },
        "model_probe_run_id": probe.get("run_id"),
        "tools_capable_models": capable,
        "aggregates": {
            "keyword_router": keyword.get("aggregate"),
            "llm_router_fallback": llm_fallback.get("aggregate"),
            "deep_agents_native": native.get("aggregate") or native.get("smoke_aggregate"),
            "domain_adaptive_native": domain_native.get("aggregate"),
        },
        "domain_profiles": domain_diff,
        "notes": [
            "Fallback e2e success is never counted as native_tool_calling_success",
            "Native / Domain-Adaptive Native are N/A until a tools-capable model is installed (user approval required to download)",
        ],
    }
    _write_json(out_dir / f"{summary['run_id']}.json", summary)
    return {
        "summary": summary,
        "probe": probe,
        "keyword_router": keyword,
        "llm_router_fallback": llm_fallback,
        "deep_agents_native": native,
        "domain_adaptive_native": domain_native,
    }


def run_full_evaluation(*, results_dir: Path | None = None, include_live: bool = True) -> dict[str, Any]:
    out_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
    selection = run_selection_benchmark(results_dir=out_dir)
    live = None
    hitl = None
    comparative = None
    if include_live:
        live = run_live_agent_benchmark(results_dir=out_dir, task_ids=None, allow_fallback=True)
        hitl = run_hitl_interrupt_resume(results_dir=out_dir)
        comparative = run_comparative_evaluation(results_dir=out_dir)
    summary = {
        "run_id": f"eval-full-{uuid.uuid4().hex[:10]}",
        "created_at": _utc_now(),
        "selection_run_id": selection.get("run_id"),
        "live_run_id": (live or {}).get("run_id"),
        "hitl_run_id": (hitl or {}).get("run_id"),
        "comparative_run_id": ((comparative or {}).get("summary") or {}).get("run_id"),
        "selection_aggregate_by_method": selection.get("aggregate_by_method"),
        "live_aggregate": (live or {}).get("aggregate"),
        "hitl": {
            "interrupt_observed": (hitl or {}).get("interrupt_observed"),
            "resume_ok": (hitl or {}).get("resume_ok"),
            "skipped": (hitl or {}).get("skipped"),
            "skip_reason": (hitl or {}).get("skip_reason"),
        },
        "comparative_conditions": ((comparative or {}).get("summary") or {}).get("conditions"),
        "ollama_status": selection.get("ollama_status"),
    }
    _write_json(out_dir / f"{summary['run_id']}.json", summary)
    return {
        "summary": summary,
        "selection": selection,
        "live": live,
        "hitl": hitl,
        "comparative": comparative,
    }
