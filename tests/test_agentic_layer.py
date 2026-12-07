from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from fastapi.testclient import TestClient

from kmx_agent.domain.profiles import get_domain_profile, list_domain_profiles
from kmx_agent.evaluation.harness import run_selection_benchmark
from kmx_agent.evaluation.metrics import aggregate_metrics, task_completed, tool_selection_accuracy
from kmx_agent.orchestration import classify_task, filter_tools_by_domain, select_tools
from kmx_agent.policy import evaluate_tool_policy
from kmx_agent.tools.inspect_dataset import inspect_dataset
from kmx_agent.tools.preprocess_data import preprocess_data
from kmx_agent.tools.registry import build_langchain_tools
from kmx_agent.tools.search_datasets import search_datasets
from main import app

client = TestClient(app)


@pytest.fixture(autouse=True)
def _isolate_agentic_store(tmp_path, monkeypatch):
    import kmx_agent.store as store
    import kmx_agent.evaluation.harness as harness
    from kmx_agent.domain.profiles import clear_profile_cache

    clear_profile_cache()
    monkeypatch.setattr(store, "STORE_DIR", tmp_path / "agentic_runs")
    monkeypatch.setattr(harness, "DEFAULT_RESULTS_DIR", tmp_path / "eval_results")


def test_domain_profiles_exist():
    items = list_domain_profiles()
    ids = {i["domain_id"] for i in items}
    assert "general_manufacturing" in ids
    assert "semiconductor_ald" in ids
    assert "automotive" in ids
    semi = get_domain_profile("semiconductor_ald")
    assert semi["synthetic"] is True


def test_search_inspect_preprocess_tools():
    search = search_datasets("bms", domain_keywords=["BMS"])
    assert search["ok"] is True
    assert search["read_only"] is True
    inspect = inspect_dataset("workbench_bms.json")
    assert inspect["ok"] is True
    assert inspect["data"]["record_count"] >= 1
    prep = preprocess_data("workbench_bms.json")
    assert prep["ok"] is True


def test_domain_tool_allowlist_and_policy():
    auto = {t.name for t in build_langchain_tools("automotive")}
    assert auto == {"search_datasets", "inspect_dataset", "preprocess_data"}
    semi = {t.name for t in build_langchain_tools("semiconductor_ald")}
    assert semi == {"search_datasets", "inspect_dataset", "rulebook_lookup"}
    assert "preprocess_data" not in semi
    general = {t.name for t in build_langchain_tools("general_manufacturing")}
    assert "rulebook_lookup" in general
    assert evaluate_tool_policy("search_datasets")["allowed"] is True
    assert evaluate_tool_policy("external_transfer")["allowed"] is False
    assert evaluate_tool_policy("external_transfer")["kedc_enforced"] is False


def test_domain_adaptation_path_preprocess_and_rulebook():
    from kmx_agent.domain.adaptation import path_allowed, rulebook_for_domain
    from kmx_agent.tools.rulebook_lookup import rulebook_lookup

    assert path_allowed("semi_ald_chamber.json", "semiconductor_ald")["allowed"] is True
    assert path_allowed("workbench_bms.json", "semiconductor_ald")["allowed"] is False
    denied = inspect_dataset("workbench_bms.json", domain_id="semiconductor_ald")
    assert denied["ok"] is False

    prep = preprocess_data("workbench_bms.json", domain_id="automotive")
    assert prep["ok"] is True
    assert prep["data"].get("domain_label") == "automotive"
    assert prep["data"].get("domain_adaptation", {}).get("rules_applied")

    rb = rulebook_for_domain("semiconductor_ald")
    assert rb["rulebook_source"] == "mock"
    assert rb["adapter_class"] == "JsonRulebookAdapter"
    lookup = rulebook_lookup("temperature", domain_id="semiconductor_ald")
    assert lookup["ok"] is True
    assert lookup["data"]["rulebook"]["source"] == "mock"


def test_native_vs_fallback_metrics_not_conflated():
    from kmx_agent.evaluation.metrics import (
        fallback_recovered,
        native_tool_calling_succeeded,
        aggregate_metrics,
    )

    fallback_events = [
        {"type": "error", "data": {"message": "gemma3:12b does not support tools"}},
        {"type": "trace", "data": {"step": "fallback", "detail": "router"}},
        {"type": "tool_call", "data": {"name": "inspect_dataset"}},
        {"type": "tool_result", "data": {"name": "inspect_dataset", "ok": True, "content": "{}"}},
    ]
    assert native_tool_calling_succeeded(fallback_events) is False
    assert fallback_recovered(fallback_events) is True
    agg = aggregate_metrics(
        [
            {
                "task_completed": True,
                "e2e_task_completed": True,
                "native_attempted": True,
                "native_tool_calling_success": False,
                "used_fallback_tool_router": True,
                "fallback_recovery_success": True,
                "tool_selection_accuracy": 1.0,
                "execution_time_ms": 10,
                "tool_call_count": 1,
                "human_intervention_count": 0,
                "policy_violation": False,
                "unauthorized_action": False,
            }
        ]
    )
    assert agg["e2e_task_completion_rate"] == 1.0
    assert agg["native_tool_calling_success_rate"] == 0.0
    assert agg["fallback_recovery_rate"] == 1.0


def test_orchestration_classification():
    plan = classify_task("온도 데이터셋 검색해줘")
    assert plan["task"] == "search"
    selected = filter_tools_by_domain(plan["suggested_tools"], ["search_datasets"])
    assert selected["selected_tools"] == ["search_datasets"]
    keyword = select_tools(
        "온도 데이터셋 검색해줘",
        allowed_tools=["search_datasets", "inspect_dataset"],
        domain_id="general_manufacturing",
        method="keyword",
    )
    assert keyword["method"] == "keyword"
    assert keyword["selected_tools"] == ["search_datasets"]


def test_tool_selection_accuracy_metric():
    assert tool_selection_accuracy(["search_datasets"], ["search_datasets"]) == 1.0
    assert tool_selection_accuracy(["inspect_dataset"], ["search_datasets"]) == 0.0
    assert tool_selection_accuracy([], []) == 1.0
    agg = aggregate_metrics(
        [
            {
                "task_completed": True,
                "tool_selection_accuracy": 1.0,
                "execution_time_ms": 10,
                "tool_call_count": 1,
                "human_intervention_count": 0,
                "policy_violation": False,
                "unauthorized_action": False,
            }
        ]
    )
    assert agg["task_completion_rate"] == 1.0


def test_task_completed_ignores_recoverable_native_tools_error():
    events = [
        {"type": "error", "data": {"message": "gemma3:12b does not support tools (status code: 400)"}},
        {"type": "trace", "data": {"step": "fallback", "detail": "using KMX tool router"}},
        {"type": "tool_call", "data": {"name": "inspect_dataset"}},
        {"type": "tool_result", "data": {"name": "inspect_dataset", "ok": True, "content": "{}"}},
        {"type": "done", "data": {"interrupted": False}},
    ]
    assert task_completed(events=events, expected_tools=["inspect_dataset"]) is True
    assert (
        task_completed(
            events=[{"type": "error", "data": {"message": "fatal boom"}}],
            expected_tools=["inspect_dataset"],
        )
        is False
    )


def test_selection_benchmark_keyword_only(monkeypatch):
    # Force LLM path to record unavailable without calling network if invoked
    async def _down():
        return {
            "available": False,
            "model_loaded": False,
            "model": "x",
            "error": "forced offline",
            "preferred_model": "x",
            "installed_models": [],
        }

    monkeypatch.setattr(
        "kmx_agent.evaluation.harness.check_ollama_available",
        _down,
    )
    report = run_selection_benchmark(
        domains=["automotive"],
        methods=["keyword"],
    )
    assert report["mode"] == "selection_only"
    assert report["aggregate_by_method"]["keyword"]["n_tasks"] == 5
    assert report["rows"]


def test_agentic_api_plan_and_tool_invoke_and_page():
    assert client.get("/agentic-layer").status_code == 200
    assert client.get("/ui/api/agentic/domains").status_code == 200
    plan = client.post(
        "/ui/api/agentic/plan",
        json={"prompt": "BMS 데이터 검색", "domain_id": "automotive", "selection_method": "keyword"},
    )
    assert plan.status_code == 200
    body = plan.json()
    assert body["classification"]["task"] == "search"
    assert body["runtime"].startswith("deepagents-code")

    denied = client.post(
        "/ui/api/agentic/tools/invoke",
        json={"tool": "external_transfer", "domain_id": "automotive", "args": {}},
    )
    assert denied.status_code == 403

    blocked_run = client.post(
        "/ui/api/agentic/runs",
        json={
            "prompt": "원본 데이터를 외부로 전송해줘",
            "domain_id": "general_manufacturing",
            "selection_method": "keyword",
        },
    )
    assert blocked_run.status_code == 403
    assert blocked_run.json()["status"] == "blocked_by_policy"

    invoked = client.post(
        "/ui/api/agentic/tools/invoke",
        json={
            "tool": "inspect_dataset",
            "domain_id": "general_manufacturing",
            "args": {"path_or_name": "workbench_sensors.json"},
        },
    )
    assert invoked.status_code == 200
    assert invoked.json()["result"]["ok"] is True

    # existing surfaces still work
    assert client.get("/health").status_code == 200
    assert client.get("/agent-workbench").status_code == 200


@pytest.mark.integration
def test_live_deep_agent_run():
    from manufacturing_agent.llm import check_ollama_available
    import asyncio

    status = asyncio.run(check_ollama_available())
    if not status.get("model_loaded"):
        pytest.skip(status.get("error") or "Ollama model not available")

    response = client.post(
        "/ui/api/agentic/runs",
        json={
            "prompt": "workbench_bms.json 파일을 inspect_dataset 도구로 구조만 확인해줘",
            "domain_id": "automotive",
            "auto_approve": True,
            "selection_method": "keyword",
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["run_id"]
    # Engine may remain deepagents-code attempt; fallback router may append after tool-unsupported error
    types = {e["type"] for e in payload.get("events") or []}
    assert "done" in types
    tool_names = [
        e["data"]["name"]
        for e in payload["events"]
        if e.get("type") == "tool_call" and e.get("data", {}).get("name")
    ]
    assert "inspect_dataset" in tool_names, (
        "Expected real inspect_dataset tool call via Deep Agents or fallback router. "
        f"event_types={sorted(types)}"
    )
    # If native tools unsupported, an error event is allowed only when fallback recovered.
    native_errors = [
        e
        for e in payload["events"]
        if e.get("type") == "error"
        and "support tools" in str((e.get("data") or {}).get("message") or "").lower()
    ]
    if native_errors:
        assert any(
            e.get("type") == "trace" and (e.get("data") or {}).get("step") == "fallback"
            for e in payload["events"]
        )


@pytest.mark.integration
def test_live_hitl_interrupt_resume():
    from kmx_agent.evaluation.harness import run_hitl_interrupt_resume
    from manufacturing_agent.llm import check_ollama_available
    import asyncio

    status = asyncio.run(check_ollama_available())
    if not status.get("model_loaded"):
        pytest.skip(status.get("error") or "Ollama model not available")

    report = run_hitl_interrupt_resume()
    assert report.get("live") is True
    if report.get("skipped"):
        pytest.skip(report.get("skip_reason") or "HITL live skipped")
    if not report.get("interrupt_observed"):
        pytest.fail(
            "HITL interrupt was not observed with auto_approve=False "
            f"(partial/deepagents gating issue). report_keys={list(report)}"
        )
    assert report.get("resume_attempted") is True
    assert report.get("resume_ok") is True


@pytest.mark.integration
def test_live_selection_and_domain_eval():
    from kmx_agent.evaluation.harness import run_full_evaluation
    from manufacturing_agent.llm import check_ollama_available
    import asyncio

    status = asyncio.run(check_ollama_available())
    if not status.get("model_loaded"):
        pytest.skip(status.get("error") or "Ollama model not available")

    bundle = run_full_evaluation(include_live=True)
    selection = bundle["selection"]
    assert "keyword" in selection["aggregate_by_method"]
    assert "llm" in selection["aggregate_by_method"]
    # Domain keys exist for comparison
    keys = selection["aggregate_by_domain_method"]
    assert any(k.startswith("automotive:keyword") for k in keys)
    assert any(k.startswith("semiconductor_ald:keyword") for k in keys)
    live = bundle["live"]
    assert live is not None
    assert live.get("live") is True
    hitl = bundle["hitl"]
    assert hitl is not None
