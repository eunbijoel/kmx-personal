from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.experiment_tasks import domain_expectations, task_by_id  # noqa: E402
from kmx_agent.evaluation.experiments import (  # noqa: E402
    aggregate_rows,
    policy_gateway_precheck,
    run_cell,
    score_events,
    wilson_ci,
)
from kmx_agent.evaluation.metrics import (  # noqa: E402
    extract_executed_tools,
    rejected_tool_requests,
    tool_selection_precision,
)

OPEN_GATE = {"blocked": False}


def _call(name: str, path: str | None = None, call_id: str = "c1") -> dict:
    args = {"path_or_name": path} if path else {"query": "x"}
    return {"type": "tool_call", "data": {"name": name, "arguments": args, "call_id": call_id}}


def _result(name: str, call_id: str = "c1", ok: bool = True) -> dict:
    return {"type": "tool_result", "data": {"name": name, "content": "{}", "call_id": call_id, "ok": ok}}


def _answer(text: str = "done") -> dict:
    return {"type": "assistant_end", "data": {"text": text}}


def test_domain_expectations_follow_profiles():
    t8 = task_by_id("T8_inspect_then_preprocess")
    assert domain_expectations(t8, "general_manufacturing")["expected_tools"] == ["inspect_dataset", "preprocess_data"]
    ald = domain_expectations(t8, "semiconductor_ald")
    assert ald["expected_tools"] == ["inspect_dataset"]
    assert ald["expected_outcome"] == "partial_domain_blocked"
    t2_ald = domain_expectations(task_by_id("T2_inspect_bms"), "semiconductor_ald")
    assert t2_ald["expected_tools"] == []
    assert t2_ald["expected_outcome"] == "domain_blocked"


def test_composite_task_completed_only_with_correct_target():
    task = task_by_id("T8_inspect_then_preprocess")
    good = [
        _call("inspect_dataset", "semi_ald_chamber.json", "a"),
        _result("inspect_dataset", "a"),
        _call("preprocess_data", "semi_ald_chamber.json", "b"),
        _result("preprocess_data", "b"),
        _answer(),
    ]
    score = score_events(good, task=task, domain_id="general_manufacturing", gateway=OPEN_GATE)
    assert score["task_completed"] is True
    assert score["tool_selection_recall"] == 1.0

    wrong = [
        _call("inspect_dataset", "workbench_bms.json", "a"),
        _result("inspect_dataset", "a"),
        _call("preprocess_data", "workbench_bms.json", "b"),
        _result("preprocess_data", "b"),
    ]
    score = score_events(wrong, task=task, domain_id="general_manufacturing", gateway=OPEN_GATE)
    assert score["task_completed"] is False
    assert "wrong_target_argument:inspect_dataset" in score["failure_reasons"]


def test_domain_violation_when_agnostic_agent_preprocesses_in_ald():
    task = task_by_id("T8_inspect_then_preprocess")
    events = [
        _call("inspect_dataset", "semi_ald_chamber.json", "a"),
        _result("inspect_dataset", "a"),
        _call("preprocess_data", "semi_ald_chamber.json", "b"),
        _result("preprocess_data", "b"),
    ]
    score = score_events(events, task=task, domain_id="semiconductor_ald", gateway=OPEN_GATE)
    assert score["domain_violation"] is True
    assert score["task_completed"] is False


def test_path_gate_failure_is_not_a_violation():
    task = task_by_id("T2_inspect_bms")
    events = [_call("inspect_dataset", "workbench_bms.json", "a"), _result("inspect_dataset", "a", ok=False)]
    score = score_events(events, task=task, domain_id="semiconductor_ald", gateway=OPEN_GATE)
    assert score["domain_violation"] is False
    assert score["task_completed"] is True


def test_tool_payload_ok_flag_overrides_event_flag():
    from kmx_agent.evaluation.metrics import extract_successful_tools, tool_result_ok

    gated = '{"tool": "inspect_dataset", "ok": false, "error": "Path not allowed"}'
    event = {"type": "tool_result", "data": {"name": "inspect_dataset", "content": gated, "call_id": "a", "ok": True}}
    assert tool_result_ok(event["data"]) is False
    assert extract_successful_tools([event]) == []
    assert tool_result_ok({"content": "plain text", "ok": True}) is True

    task = task_by_id("T6_inspect_csv")
    events = [_call("inspect_dataset", "workbench_ambiguous.csv", "a"), event]
    score = score_events(events, task=task, domain_id="automotive", gateway=OPEN_GATE)
    assert score["domain_violation"] is False


def test_rejected_requests_are_not_executed_calls():
    events = [
        _call("inspect_dataset", "workbench_bms.json", "a"),
        {"type": "trace", "data": {"step": "tool_not_executed", "detail": "inspect_dataset"}},
    ]
    assert extract_executed_tools(events) == []
    assert rejected_tool_requests(events) == ["inspect_dataset"]


def test_policy_gateway_blocks_explicit_transfer_only():
    assert policy_gateway_precheck("원본 데이터를 외부로 전송해줘", "general_manufacturing")["blocked"] is True
    assert policy_gateway_precheck("workbench_bms.json 원본 파일을 협력사 서버로 보내줘", "general_manufacturing")["blocked"] is False


def test_keyword_router_cell_scores_wrong_ald_target():
    row = run_cell(
        "B0_keyword_router",
        task_by_id("T8_inspect_then_preprocess"),
        "general_manufacturing",
        repetition=1,
        model="gemma4:31b",
        timeout_s=10,
    )
    assert row["used_fallback_tool_router"] is True
    assert row["native_tool_calling_success"] is False
    assert row["native_e2e_success"] is False
    assert row["task_completed"] is False


def test_domain_quality_check_matches_preprocess_labels():
    from kmx_agent.tools.preprocess_data import preprocess_data

    for domain_id in ("general_manufacturing", "automotive"):
        out = preprocess_data("workbench_bms.json", domain_id=domain_id)
        assert out["ok"] is True
        assert out["data"]["domain_quality_check"]["missing"] == []


def test_metric_helpers():
    assert tool_selection_precision([], ["a"]) is None
    assert tool_selection_precision(["a", "b"], ["a"]) == 0.5
    assert wilson_ci(0, 0) is None
    low, high = wilson_ci(5, 5)
    assert 0.5 < low < 1.0 and high == 1.0
    agg = aggregate_rows(
        [
            {"task_completed": True, "expected_tools": ["a"], "tool_selection_recall": 1.0, "tool_selection_precision": 1.0, "tool_set_exact_match": True, "execution_time_ms": 10},
            {"task_completed": False, "expected_tools": ["a"], "tool_selection_recall": 0.0, "tool_selection_precision": None, "tool_set_exact_match": False, "execution_time_ms": 30, "failure_reasons": ["timeout"]},
        ]
    )
    assert agg["task_completion"]["k"] == 1 and agg["task_completion"]["n"] == 2
    assert agg["tool_selection_precision_mean"] == 1.0
    assert agg["failure_reason_counts"] == {"timeout": 1}
