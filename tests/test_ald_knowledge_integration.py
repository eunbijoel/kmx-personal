"""Unit tests for ALD knowledge tools and K0–K3 wiring. No 720-run study."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.ald_tasks import VISIBLE_TOOLS, build_tasks, condition_snapshot
from kmx_agent.evaluation.knowledge_gold import quality_snapshot, step_mean_max, zone_deviation
from kmx_agent.evaluation.knowledge_study import assemble_context, condition_flags, judge_answer
from kmx_agent.knowledge.ald_field_dictionary import load_ald_field_dictionary, passages_from_dictionary
from kmx_agent.tools.registry import ANALYSIS_TOOL_SPECS, TOOL_SPECS, build_langchain_tools
from kmx_agent.tools.summarize_quality import summarize_quality
from kmx_agent.tools.trace_stats import setpoint_deviation, trace_step_summary

FIXTURE = ROOT / "tests" / "fixtures" / "ald_trace_mini.csv"


@pytest.fixture()
def mini(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "ald_trace_mini.csv"
    target.write_text(FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setenv("KMX_EXTRA_DATA_ROOT", str(tmp_path))
    return target


def test_analysis_tools_are_not_in_base_tool_specs():
    for name in ANALYSIS_TOOL_SPECS:
        assert name not in TOOL_SPECS


def test_semiconductor_ald_profile_still_excludes_analysis_tools_by_default():
    from kmx_agent.domain.profiles import allowed_tools_for

    allowed = set(allowed_tools_for("semiconductor_ald"))
    assert "preprocess_data" not in allowed
    for name in ("summarize_quality", "trace_step_summary", "setpoint_deviation"):
        assert name not in allowed


def test_dictionary_is_data_backed_and_separate_from_gold():
    doc = load_ald_field_dictionary()
    names = {item["name"] for item in doc["fields"]}
    assert {"TempAct_C", "TempSet_C", "VG11", "Step ID"} <= names
    assert any(pair["step_name"] == "DEPO1" and pair["step_id"] == "49" for pair in doc["step_pairs_verified"])
    experimental = [rule for rule in doc["analysis_rules"] if rule["rule_class"] == "experimental_rule"]
    assert experimental
    passages = passages_from_dictionary(doc)
    blob = " ".join(item["text"] for item in passages)
    assert "TempAct_C" in blob and "DEPO1" in blob
    assert "mean_abs_deviation" not in blob


def test_trace_and_setpoint_match_independent_gold(mini: Path):
    gold_step = step_mean_max(mini, "116", "VG11")
    gold_zone = zone_deviation(mini, "116", "C", abs_threshold=5.0)
    step = trace_step_summary(str(mini), "116", "VG11")
    zone = setpoint_deviation(str(mini), "116", "C", abs_threshold=5.0)
    assert step["ok"] is True
    assert step["data"]["count"] == gold_step["count"] == 3
    assert step["data"]["mean"] == gold_step["mean"] == pytest.approx(1.2)
    assert step["data"]["min"] == gold_step["min"]
    assert step["data"]["max"] == gold_step["max"] == 1.4
    assert step["data"]["std"] == gold_step["std"]
    assert zone["ok"] is True
    assert zone["data"]["mean_abs_deviation"] == gold_zone["mean_abs_deviation"]
    assert zone["data"]["max_abs_deviation"] == gold_zone["max_abs_deviation"]
    assert zone["data"]["threshold_exceed_count"] == gold_zone["threshold_exceed_count"] == 0
    assert zone["data"]["threshold_rule_class"] == "experimental_rule"


def test_setpoint_missing_columns_do_not_invent_values(mini: Path):
    text = mini.read_text(encoding="utf-8").replace("TempSet_C", "TempSet_MISSING")
    broken = mini.with_name("broken.csv")
    broken.write_text(text, encoding="utf-8")
    result = setpoint_deviation(str(broken), "116", "C")
    assert result["ok"] is False
    assert "synthetic" in result["error"].lower() or "missing" in result["error"].lower()


def test_trace_without_step_id_is_unsupported(mini: Path):
    text = mini.read_text(encoding="utf-8").replace("Step ID", "Phase")
    broken = mini.with_name("no_step.csv")
    broken.write_text(text, encoding="utf-8")
    result = trace_step_summary(str(broken), "116", "VG11")
    assert result["ok"] is False
    assert "Step ID" in result["error"]


def test_summarize_quality_reports_shape(mini: Path):
    gold = quality_snapshot(mini)
    payload = summarize_quality(str(mini))
    assert payload["ok"] is True
    data = payload["data"]
    assert data["record_count"] == gold["record_count"] == 5
    assert data["column_count"] == gold["column_count"]
    assert data["duplicate_row_count"] == 0
    assert "TempAct_C" in data["numeric_distributions"]


def test_k_conditions_differ_only_by_knowledge():
    query = "TempAct_C DEPO1 VG11 Step ID 116"
    snaps = {condition: condition_snapshot(condition, query) for condition in ("K0", "K1", "K2", "K3")}
    for condition, snap in snaps.items():
        assert snap["visible_tools"] == VISIBLE_TOOLS
        flags = condition_flags(condition)
        assert snap["procedural_knowledge"] is flags["domain_prompt"]
        assert snap["domain_knowledge"] is flags["retrieval"]
    assert "Domain procedure" not in snaps["K0"]["system_context_text"]
    assert "summarize_quality" in snaps["K1"]["system_context_text"]
    assert snaps["K2"]["retrieved_study_passages"]
    assert "Domain procedure" in snaps["K3"]["system_context_text"]
    assert snaps["K3"]["retrieved_study_passages"]


def test_build_tasks_gold_is_file_derived(mini: Path):
    tasks = build_tasks(eval_csv=mini, anomaly_csv=mini)
    ids = [task["task_id"] for task in tasks]
    assert ids == ["A1", "A2", "A3", "A4", "A5"]
    a4 = next(task for task in tasks if task["task_id"] == "A4")
    assert a4["gold"]["fields"]["count"] == 3
    answer = "count: 3 mean: 1.2 max: 1.4"
    judged = judge_answer(answer, a4["gold"])
    assert judged["output_accurate"] is True
    assert judged["faithful"] is True


def test_visible_override_registers_analysis_tools_without_profile_change():
    names = [tool.name for tool in build_langchain_tools("semiconductor_ald", visible_tools=VISIBLE_TOOLS)]
    assert set(VISIBLE_TOOLS) <= set(names)
    default = [tool.name for tool in build_langchain_tools("semiconductor_ald")]
    assert "setpoint_deviation" not in default
