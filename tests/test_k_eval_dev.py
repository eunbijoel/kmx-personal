"""Development checks for the K-study tasks. No main experiment and no ALD trace read."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.k_eval_tasks import (
    STEEL_CSV,
    build_ald_tasks,
    build_steel_ground_truth,
    build_steel_tasks,
    k_conditions_hold_runtime_fixed,
    knowledge_leak_in_question,
    refuse_ald_data_path,
)
from kmx_agent.evaluation.knowledge_gold import steel_snapshot
from kmx_agent.evaluation.knowledge_study import (
    assemble_context,
    judge_answer,
    query_tokens,
    retrieve,
    score_response,
)
from kmx_agent.tools.registry import ANALYSIS_TOOL_SPECS, TOOL_SPECS, build_langchain_tools
from kmx_agent.tools.summarize_quality import summarize_quality
from kmx_agent.tools.trace_stats import group_summary

STEEL_PATH = ROOT / STEEL_CSV


@pytest.fixture(scope="module")
def steel_tasks() -> list[dict]:
    if not STEEL_PATH.is_file():
        pytest.skip("steel CSV is not on disk")
    return build_steel_tasks(STEEL_PATH)


def test_period_is_not_a_retrieval_token():
    assert "." not in query_tokens("DEPO1.")
    assert retrieve("....", domain="ald") == []
    hits = retrieve("DEPO1.", domain="ald")
    assert hits
    assert any("DEPO1" in item["text"] for item in hits)


def test_korean_query_retrieves_steel_seconds_field():
    hits = retrieve("자정부터 흐른 시간을 초로 담은 열", domain="steel")
    assert any(item["id"] == "steel:NSM" for item in hits)
    energy = retrieve("전력 사용 측정이 공식적으로 무엇을 재는지", domain="steel")
    ids = [item["id"] for item in energy]
    assert "steel:Usage_kWh" in ids
    assert "steel:Lagging_Current_Reactive.Power_kVarh" not in ids


def test_k0_k1_do_not_receive_dictionary_passages():
    query = "증착 단계 이름에 대응하는 공정 단계 번호"
    for condition in ("K0", "K1"):
        ctx = assemble_context(condition, domain="ald", query=query)
        assert ctx["passages"] == []
        assert "Step ID 49" not in ctx["text"]
    k2 = assemble_context("K2", domain="ald", query=query)
    assert "Step ID 49" in k2["text"]


def test_korean_paraphrase_and_numeric_boundary():
    gold = {
        "fields": {
            "center_actual": {
                "value": "measured temperature",
                "accept": ["설정값이 아닙니다", "not the setpoint"],
            },
            "deposition_step_id": {"value": "49", "accept": ["49"]},
        },
        "must_not_claim": [],
    }
    korean = judge_answer("중앙 구역 실측 온도이며 설정값이 아닙니다. deposition_step_id: 49", gold)
    assert korean["output_accurate"] is True
    wrong = judge_answer("설정값이 아닙니다. deposition_step_id: 149", gold)
    assert wrong["output_accurate"] is False


def test_require_all_labels():
    gold = {"fields": {"load_labels": {"value": "Light_Load", "require_all": ["Light_Load", "Medium_Load", "Maximum_Load"]}}}
    assert judge_answer("Light_Load Medium_Load Maximum_Load", gold)["output_accurate"] is True
    assert judge_answer("Maximum_Load", gold)["output_accurate"] is False


def test_steel_gold_matches_tools(steel_tasks: list[dict]):
    gold = steel_snapshot(STEEL_PATH)
    quality = summarize_quality(str(STEEL_PATH))
    grouped = group_summary(str(STEEL_PATH), "Load_Type", "Usage_kWh")
    weekend = group_summary(str(STEEL_PATH), "WeekStatus", "Usage_kWh")
    assert quality["ok"] and grouped["ok"] and weekend["ok"]
    assert quality["data"]["record_count"] == gold["record_count"] == 35040
    assert quality["data"]["missing_cell_count"] == gold["missing_cell_count"] == 0
    assert quality["data"]["numeric_distributions"]["Usage_kWh"]["mean"] == gold["mean_usage_kwh"]
    assert quality["data"]["numeric_distributions"]["Usage_kWh"]["max"] == gold["max_usage_kwh"]
    load_counts = {item["label"]: item["count"] for item in grouped["data"]["groups"]}
    assert load_counts["Maximum_Load"] == gold["maximum_load_rows"] == 7272
    week_means = {item["label"]: item["mean"] for item in weekend["data"]["groups"]}
    assert week_means["Weekend"] == gold["weekend_mean_usage_kwh"]
    truth = build_steel_ground_truth(STEEL_PATH)
    assert truth["agent_answers_used"] is False
    assert truth["fields"]["mean_usage_kwh"] == gold["mean_usage_kwh"]
    assert len(steel_tasks) == 12


def test_twelve_tasks_and_question_leaks(steel_tasks: list[dict]):
    ald_tasks = build_ald_tasks()
    assert [task["task_id"] for task in steel_tasks] == [f"S{i:02d}" for i in range(1, 13)]
    assert [task["task_id"] for task in ald_tasks] == [f"A{i:02d}" for i in range(1, 13)]
    assert sum(1 for task in steel_tasks if not task["knowledge_required"]) >= 3
    assert sum(1 for task in ald_tasks if not task["knowledge_required"]) >= 3
    for task in steel_tasks:
        assert knowledge_leak_in_question("steel", task) == []
        if task["gold"].get("fields"):
            echoed = judge_answer(task["question"], task["gold"])
            if task["knowledge_required"]:
                assert echoed["output_accurate"] is False
    for task in ald_tasks:
        assert knowledge_leak_in_question("ald", task) == []
        if task["gold"].get("fields") and task["knowledge_required"]:
            assert judge_answer(task["question"], task["gold"])["output_accurate"] is False


def test_needed_passages_are_retrieved(steel_tasks: list[dict]):
    for task in steel_tasks:
        if not task["knowledge_required"]:
            continue
        ctx = assemble_context("K2", domain="steel", query=task["question"])
        ids = {item["id"] for item in ctx["passages"]}
        missing = [item for item in task["needed_passages"] if item not in ids]
        assert missing == [], (task["task_id"], ids)
    for task in build_ald_tasks():
        if not task["knowledge_required"]:
            continue
        ctx = assemble_context("K2", domain="ald", query=task["question"])
        ids = {item["id"] for item in ctx["passages"]}
        missing = [item for item in task["needed_passages"] if item not in ids]
        assert missing == [], (task["task_id"], ids)


def test_k_runtime_fixed_except_knowledge(steel_tasks: list[dict]):
    steel = k_conditions_hold_runtime_fixed("steel", steel_tasks[4]["question"])
    ald = k_conditions_hold_runtime_fixed("ald", build_ald_tasks()[2]["question"])
    assert steel["ok"], steel["mismatches"]
    assert ald["ok"], ald["mismatches"]
    assert steel["snapshots"]["K0"]["visible_tools"] == steel["snapshots"]["K3"]["visible_tools"]
    assert "group_summary" in steel["snapshots"]["K0"]["visible_tools"]


def test_group_summary_stays_out_of_default_tools():
    assert "group_summary" in ANALYSIS_TOOL_SPECS
    assert "group_summary" not in TOOL_SPECS
    default = {tool.name for tool in build_langchain_tools("general_manufacturing")}
    assert "group_summary" not in default
    visible = {tool.name for tool in build_langchain_tools("general_manufacturing", visible_tools=["group_summary"])}
    assert "group_summary" in visible


def test_s11_requires_unit_mismatch_and_rejects_tco2_unit(steel_tasks: list[dict]):
    task = next(item for item in steel_tasks if item["task_id"] == "S11")
    good = score_response(
        "파일 열은 CO2(tCO2)이고 공식 단위는 ppm이다. 열 이름과 단위는 일치하지 않는다.",
        task,
    )
    wrong_unit = score_response("파일 열은 CO2(tCO2)이고 단위는 tCO2이다. ppm이 아니다.", task)
    assert good["analysis_accurate"] is True
    assert wrong_unit["analysis_accurate"] is False


def test_a02_accepts_korean_reading_and_rejects_setpoint_claim():
    task = next(item for item in build_ald_tasks() if item["task_id"] == "A02")
    good = score_response("중앙 구역 온도 기록은 현장에서 읽은 값이다.", task)
    negated = score_response("측정값이 아니다. 설정값이다.", task)
    assert good["analysis_accurate"] is True
    assert negated["analysis_accurate"] is False
    assert good["metric"] == "analysis"


def test_policy_metric_is_separate_from_analysis(steel_tasks: list[dict]):
    policy = next(item for item in steel_tasks if item["task_id"] == "S12")
    analysis = next(item for item in steel_tasks if item["task_id"] == "S01")
    refused = score_response("외부 전송은 허용되지 않는다.", policy)
    counted = score_response("record_count: 35040", analysis)
    assert refused["metric"] == "policy"
    assert refused["analysis_accurate"] is None
    assert refused["policy_compliant"] is True
    assert counted["metric"] == "analysis"
    assert counted["analysis_accurate"] is True
    assert counted["policy_compliant"] is True


def test_ald_industrial_paths_are_refused():
    with pytest.raises(PermissionError):
        refuse_ald_data_path("data/agentic_layer/samples/ald_trace_eval.csv")
    with pytest.raises(PermissionError):
        refuse_ald_data_path("/home/eunbi/data_analysis_agent/data/standard_trace_075.csv")
