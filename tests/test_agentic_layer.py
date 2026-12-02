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
from kmx_agent.orchestration import classify_task, filter_tools_by_domain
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

    monkeypatch.setattr(store, "STORE_DIR", tmp_path / "agentic_runs")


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
    tools = build_langchain_tools("automotive")
    names = {t.name for t in tools}
    assert names == {"search_datasets", "inspect_dataset", "preprocess_data"}
    assert evaluate_tool_policy("search_datasets")["allowed"] is True
    assert evaluate_tool_policy("external_transfer")["allowed"] is False
    assert evaluate_tool_policy("external_transfer")["kedc_enforced"] is False


def test_orchestration_classification():
    plan = classify_task("온도 데이터셋 검색해줘")
    assert plan["task"] == "search"
    selected = filter_tools_by_domain(plan["suggested_tools"], ["search_datasets"])
    assert selected["selected_tools"] == ["search_datasets"]


def test_agentic_api_plan_and_tool_invoke_and_page():
    assert client.get("/agentic-layer").status_code == 200
    assert client.get("/ui/api/agentic/domains").status_code == 200
    plan = client.post(
        "/ui/api/agentic/plan",
        json={"prompt": "BMS 데이터 검색", "domain_id": "automotive"},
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
        },
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["run_id"]
    assert payload["evidence"]["engine"] == "deepagents-code"
    types = {e["type"] for e in payload.get("events") or []}
    assert "done" in types or "error" in types
