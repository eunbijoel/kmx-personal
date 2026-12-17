import os
from pathlib import Path

import pytest

from kmx_agent.evaluation.knowledge_gold import step_mean_max, zone_deviation
from kmx_agent.evaluation.knowledge_study import (
    STUDY_CORPUS,
    assemble_context,
    filter_rulebook_hits,
    judge_answer,
    retrieve,
    rulebook_leaks_study_fact,
    task_level_contrast,
)
from kmx_agent.tools.rulebook_lookup import rulebook_lookup
from kmx_agent.tools.trace_stats import setpoint_deviation, trace_step_summary
from manufacturing_agent.rulebook.factory import get_rulebook_adapter

FIXTURE = """Step ID,Step Name,TempAct_C,TempSet_C,VG11
49,DEPO1,10,12,1
49,DEPO1,14,12,3
0,STANDBY,1,1,0
"""


@pytest.fixture()
def trace_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KMX_EXTRA_DATA_ROOT", str(tmp_path))
    path = tmp_path / "dev_trace.csv"
    path.write_text(FIXTURE, encoding="utf-8")
    return path


def test_ald_trace_facts_are_not_in_either_rulebook():
    for source in ("mock", "field_dictionary"):
        adapter = get_rulebook_adapter(source)
        for query in ("DEPO1", "VG11", "MFCMon_DCS", "Step ID 49"):
            assert rulebook_leaks_study_fact(adapter.search(query, limit=5)) == []


def test_temperature_substring_is_shared_not_study_knowledge():
    hits = get_rulebook_adapter("field_dictionary").search("TempAct_C", limit=5)
    assert hits, "generic temperature match is existing rulebook behavior"
    assert rulebook_leaks_study_fact(hits) == []
    assert filter_rulebook_hits(hits) == hits


def test_k0_and_k1_do_not_receive_corpus():
    query = "What is DEPO1 and VG11?"
    assert retrieve(query)
    for condition in ("K0", "K1"):
        ctx = assemble_context(condition, domain="ald", query=query)
        assert ctx["passages"] == []
        for passage in STUDY_CORPUS:
            assert passage["text"] not in ctx["text"]
    k1 = assemble_context("K1", domain="ald", query=query)
    k2 = assemble_context("K2", domain="ald", query=query)
    assert "Domain procedure" in k1["text"]
    assert "Domain procedure" not in k2["text"]
    assert "DEPO1 has Step ID 49" in k2["text"]
    assert "Step ID 49" not in k1["text"]


def test_tool_matches_independent_gold(trace_file: Path):
    gold_step = step_mean_max(trace_file, "49", "VG11")
    gold_zone = zone_deviation(trace_file, "49", "C")
    tool_step = trace_step_summary(str(trace_file), "49", "VG11")
    tool_zone = setpoint_deviation(str(trace_file), "49", "C")
    assert tool_step["ok"] is True
    assert tool_step["data"]["count"] == gold_step["count"] == 2
    assert tool_step["data"]["mean"] == gold_step["mean"] == 2.0
    assert tool_step["data"]["max"] == gold_step["max"] == 3.0
    assert tool_zone["data"]["mean_abs_deviation"] == gold_zone["mean_abs_deviation"] == 2.0


def test_accuracy_requires_fields_and_faithfulness_allows_omission():
    gold = {"fields": {"mean": 2.0, "count": 2}, "must_not_claim": ["film thickness"]}
    omitted = judge_answer("count=2", gold)
    assert omitted["output_accurate"] is False and omitted["faithful"] is True
    wrong = judge_answer("mean=9 count=2", gold)
    assert wrong["output_accurate"] is False and wrong["faithful"] is False
    banned = judge_answer("mean=2 count=2 and film thickness is 10", gold)
    assert banned["output_accurate"] is True and banned["faithful"] is False
    good = judge_answer("mean=2 count=2", gold)
    assert good["output_accurate"] is True and good["faithful"] is True


def test_task_bootstrap_does_not_count_repetitions_as_samples():
    rows_a, rows_b = [], []
    for task, rate in (("T1", 1.0), ("T2", 0.0)):
        for rep in range(10):
            rows_a.append({"task_id": task, "rep": rep, "accurate": rate})
            rows_b.append({"task_id": task, "rep": rep, "accurate": 0.0})
    result = task_level_contrast(rows_a, rows_b, "accurate", n_boot=200)
    assert result["n_tasks"] == 2
    assert result["n_rows_a"] == 20
    assert result["sample_unit"] == "task"
    assert result["diff_task_mean"] == pytest.approx(0.5)


def test_development_pilot_does_not_touch_extended_runs(trace_file: Path):
    """One fixture task, no model call, no eval-ext directory."""
    from kmx_agent.tools.rulebook_lookup import rulebook_lookup as lookup

    filtered = filter_rulebook_hits(lookup("DEPO1 TempAct_C", domain_id="general_manufacturing")["data"]["hits"])
    assert rulebook_leaks_study_fact(filtered) == []
    gold = {
        "fields": {"mean": step_mean_max(trace_file, "49", "VG11")["mean"], "count": 2},
        "must_not_claim": ["film thickness"],
    }
    answer = f"mean={gold['fields']['mean']} count={gold['fields']['count']}"
    judged = judge_answer(answer, gold)
    assert judged["output_accurate"] and judged["faithful"]
    assert os.environ["KMX_EXTRA_DATA_ROOT"]
