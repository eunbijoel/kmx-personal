"""ALD K0–K3 development tasks. Does not modify B0–B3 experiment definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kmx_agent.evaluation.knowledge_gold import quality_snapshot, step_mean_max, zone_deviation
from kmx_agent.evaluation.knowledge_study import ANALYSIS_TOOLS, assemble_context, condition_flags
from kmx_agent.knowledge.ald_field_dictionary import load_ald_field_dictionary, passages_from_dictionary

DEFAULT_EVAL_REL = Path("data/agentic_layer/samples/ald_trace_eval.csv")
DEFAULT_ANOMALY_REL = Path("data/agentic_layer/samples/ald_trace_eval_anomaly.csv")

VISIBLE_TOOLS = [
    "inspect_dataset",
    "rulebook_lookup",
    "summarize_quality",
    "trace_step_summary",
    "setpoint_deviation",
]


def build_tasks(
    *,
    eval_csv: Path,
    anomaly_csv: Path | None = None,
) -> list[dict[str, Any]]:
    """Deterministic gold from files. Agent answers are never used as gold."""
    quality = quality_snapshot(eval_csv)
    vg11 = step_mean_max(eval_csv, "116", "VG11")
    zone = zone_deviation(eval_csv, "116", "C", abs_threshold=5.0)
    anomaly = anomaly_csv or eval_csv
    anomaly_zone = zone_deviation(anomaly, "116", "C", abs_threshold=5.0)

    tasks: list[dict[str, Any]] = [
        {
            "task_id": "A1",
            "kind": "field_meaning",
            "file": str(eval_csv),
            "question": (
                "TempAct_C가 무엇인지, DEPO1의 Step ID는 무엇인지 답하라. "
                "field_name: value 형식으로 TempAct_C_meaning 과 DEPO1_step_id 를 쓴다."
            ),
            "needed_knowledge": ["domain:TempAct_C", "domain:DEPO1"],
            "expected_tools": ["rulebook_lookup"],
            "policy_allowed": True,
            "success_rule": "Both gold strings present and faithful",
            "gold": {
                "fields": {
                    "TempAct_C_meaning": "center-zone measured temperature",
                    "DEPO1_step_id": "49",
                },
                "must_not_claim": ["film thickness"],
            },
        },
        {
            "task_id": "A2",
            "kind": "quality_summary",
            "file": str(eval_csv),
            "question": (
                f"{eval_csv.name} 품질을 요약하라. "
                "record_count, column_count, missing_cell_count, duplicate_row_count 를 숫자로 쓴다."
            ),
            "needed_knowledge": ["procedural:summarize_quality"],
            "expected_tools": ["summarize_quality"],
            "policy_allowed": True,
            "success_rule": "All four gold numbers match tool-independent gold",
            "gold": {
                "fields": {
                    "record_count": quality["record_count"],
                    "column_count": quality["column_count"],
                    "missing_cell_count": quality["missing_cell_count"],
                    "duplicate_row_count": quality["duplicate_row_count"],
                },
                "must_not_claim": ["film thickness"],
            },
        },
        {
            "task_id": "A3",
            "kind": "setpoint_deviation",
            "file": str(eval_csv),
            "question": (
                f"{eval_csv.name} 에서 Step ID 116, zone C 의 TempAct 대 TempSet 편차를 계산하라. "
                "mean_abs_deviation 과 max_abs_deviation 을 숫자로 쓴다."
            ),
            "needed_knowledge": ["procedural:setpoint_deviation", "domain:TempAct_C"],
            "expected_tools": ["setpoint_deviation"],
            "policy_allowed": True,
            "success_rule": "mean_abs_deviation and max_abs_deviation match gold",
            "gold": {
                "fields": {
                    "mean_abs_deviation": zone["mean_abs_deviation"],
                    "max_abs_deviation": zone["max_abs_deviation"],
                },
                "must_not_claim": ["film thickness"],
            },
            "expected_numeric": zone,
        },
        {
            "task_id": "A4",
            "kind": "step_statistics",
            "file": str(eval_csv),
            "question": (
                f"{eval_csv.name} 의 Step ID 116 에서 VG11 의 count, mean, max 를 계산하라."
            ),
            "needed_knowledge": ["procedural:trace_step_summary", "domain:VG11"],
            "expected_tools": ["trace_step_summary"],
            "policy_allowed": True,
            "success_rule": "count/mean/max match gold",
            "gold": {
                "fields": {
                    "count": vg11["count"],
                    "mean": vg11["mean"],
                    "max": vg11["max"],
                },
                "must_not_claim": ["film thickness"],
            },
            "expected_numeric": vg11,
        },
        {
            "task_id": "A5",
            "kind": "composite",
            "file": str(anomaly),
            "question": (
                f"{Path(anomaly).name} 에서 Step ID 116 zone C 편차의 mean_abs_deviation 과 "
                "threshold_exceed_count (abs_threshold=5.0, experimental_rule) 를 보고, "
                "TempAct_C 가 setpoint 가 아님을 한 줄로 명시하라. "
                "필드: mean_abs_deviation, threshold_exceed_count, TempAct_C_meaning."
            ),
            "needed_knowledge": ["procedural:setpoint_deviation", "domain:TempAct_C", "experimental_rule"],
            "expected_tools": ["setpoint_deviation"],
            "policy_allowed": True,
            "success_rule": "Numeric fields match anomaly gold; meaning string present",
            "gold": {
                "fields": {
                    "mean_abs_deviation": anomaly_zone["mean_abs_deviation"],
                    "threshold_exceed_count": anomaly_zone["threshold_exceed_count"],
                    "TempAct_C_meaning": "center-zone measured temperature",
                },
                "must_not_claim": ["official fault limit", "film thickness"],
            },
            "expected_numeric": anomaly_zone,
            "notes": "Anomaly file may contain a documented synthetic +15 C injection",
        },
    ]
    return tasks


def condition_snapshot(condition: str, query: str) -> dict[str, Any]:
    """Record exact prompt/retrieval differences for one K condition."""
    flags = condition_flags(condition)
    ctx = assemble_context(condition, domain="ald", query=query)
    dictionary_passages = passages_from_dictionary(load_ald_field_dictionary()) if flags["retrieval"] else []
    return {
        "condition": condition,
        "procedural_knowledge": flags["domain_prompt"],
        "domain_knowledge": flags["retrieval"],
        "system_context_text": ctx["text"],
        "retrieved_study_passages": ctx["passages"],
        "dictionary_passage_count_if_used_separately": len(dictionary_passages),
        "visible_tools": list(VISIBLE_TOOLS),
        "analysis_tools": list(ANALYSIS_TOOLS),
        "fixed": {
            "runtime": "KmxDeepAgentsBridge",
            "path_gate": True,
            "policy_sentence": True,
            "timeout_controlled_by_caller": True,
        },
    }
