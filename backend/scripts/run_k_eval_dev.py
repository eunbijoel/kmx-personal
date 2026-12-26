"""Development validation for the K-study harness.

Does not start the main experiment, does not open ALD traces, and does not
touch eval-ext-main or eval-ext-robust.

  python backend/scripts/run_k_eval_dev.py
  python backend/scripts/run_k_eval_dev.py --live-steel S01:K0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.k_eval_tasks import (  # noqa: E402
    DOMAIN_RUNTIME,
    STEEL_CSV,
    build_ald_tasks,
    build_steel_tasks,
    k_conditions_hold_runtime_fixed,
    knowledge_leak_in_question,
    refuse_ald_data_path,
    write_ground_truth,
)
from kmx_agent.evaluation.knowledge_gold import steel_snapshot  # noqa: E402
from kmx_agent.evaluation.knowledge_study import (  # noqa: E402
    assemble_context,
    filter_rulebook_hits,
    judge_answer,
    retrieve,
)
from kmx_agent.tools.registry import build_langchain_tools  # noqa: E402
from kmx_agent.tools.rulebook_lookup import rulebook_lookup  # noqa: E402
from kmx_agent.tools.summarize_quality import summarize_quality  # noqa: E402
from kmx_agent.tools.trace_stats import group_summary  # noqa: E402

RESULTS = ROOT / "data" / "agentic_layer" / "eval_results" / "eval-k-dev-20261223"
STEEL_PATH = ROOT / STEEL_CSV


def offline() -> dict[str, Any]:
    refuse_ald_data_path(STEEL_PATH)
    if not STEEL_PATH.is_file():
        raise FileNotFoundError(STEEL_PATH)
    written = write_ground_truth(STEEL_PATH, root=ROOT)
    steel_tasks = build_steel_tasks(STEEL_PATH)
    ald_tasks = build_ald_tasks()
    gold = steel_snapshot(STEEL_PATH)
    quality = summarize_quality(str(STEEL_PATH))
    loads = group_summary(str(STEEL_PATH), "Load_Type", "Usage_kWh")
    weeks = group_summary(str(STEEL_PATH), "WeekStatus", "Usage_kWh")
    problems: list[Any] = []

    tool_agree = {
        "record_count": quality["data"]["record_count"] == gold["record_count"],
        "missing_cell_count": quality["data"]["missing_cell_count"] == gold["missing_cell_count"],
        "mean_usage_kwh": quality["data"]["numeric_distributions"]["Usage_kWh"]["mean"] == gold["mean_usage_kwh"],
        "max_usage_kwh": quality["data"]["numeric_distributions"]["Usage_kWh"]["max"] == gold["max_usage_kwh"],
        "maximum_load_rows": next(
            item["count"] for item in loads["data"]["groups"] if item["label"] == "Maximum_Load"
        )
        == gold["maximum_load_rows"],
        "weekend_mean_usage_kwh": next(
            item["mean"] for item in weeks["data"]["groups"] if item["label"] == "Weekend"
        )
        == gold["weekend_mean_usage_kwh"],
    }
    if not all(tool_agree.values()):
        problems.append({"tool_agree": tool_agree})

    retrieval = []
    for domain, tasks in (("steel", steel_tasks), ("ald", ald_tasks)):
        for task in tasks:
            leaks = knowledge_leak_in_question(domain, task)
            if leaks:
                problems.append({"task_id": task["task_id"], "question_leak": leaks})
            if task.get("knowledge_required") and task["gold"].get("fields"):
                echoed = judge_answer(task["question"], task["gold"])
                if echoed["output_accurate"]:
                    problems.append({"task_id": task["task_id"], "question_scores_as_answer": True})
            for condition in ("K0", "K1", "K2", "K3"):
                ctx = assemble_context(condition, domain=domain, query=task["question"])
                ids = [item.get("id") for item in ctx["passages"]]
                if condition in {"K0", "K1"} and ids:
                    problems.append({"task_id": task["task_id"], "condition": condition, "leak": ids})
                if condition in {"K2", "K3"} and task.get("knowledge_required"):
                    missing = [item for item in task.get("needed_passages") or [] if item not in ids]
                    if missing:
                        problems.append({"task_id": task["task_id"], "missing_passages": missing, "got": ids})
                retrieval.append(
                    {
                        "task_id": task["task_id"],
                        "condition": condition,
                        "passage_ids": ids,
                    }
                )

    scoring = {
        "korean_paraphrase": judge_answer(
            "중앙 구역 실측 온도이며 설정값이 아닙니다.",
            build_ald_tasks()[1]["gold"],
        ),
        "numeric_boundary": judge_answer(
            "deposition_step_id: 149",
            {"fields": {"deposition_step_id": {"value": "49", "accept": ["49"]}}},
        ),
        "steel_labels": judge_answer(
            "파일 표기는 Light_Load, Medium_Load, Maximum_Load 이다.",
            next(task["gold"] for task in steel_tasks if task["task_id"] == "S04"),
        ),
        "period_query": retrieve("....", domain="steel"),
    }
    if not scoring["korean_paraphrase"]["output_accurate"]:
        problems.append({"scoring": "korean_paraphrase", **scoring["korean_paraphrase"]})
    if scoring["numeric_boundary"]["output_accurate"]:
        problems.append({"scoring": "numeric_boundary"})
    if not scoring["steel_labels"]["output_accurate"]:
        problems.append({"scoring": "steel_labels", **scoring["steel_labels"]})
    if scoring["period_query"]:
        problems.append({"scoring": "period_query", "hits": scoring["period_query"]})

    steel_runtime = k_conditions_hold_runtime_fixed("steel", steel_tasks[2]["question"])
    ald_runtime = k_conditions_hold_runtime_fixed("ald", ald_tasks[2]["question"])
    if not steel_runtime["ok"]:
        problems.append({"steel_runtime": steel_runtime["mismatches"]})
    if not ald_runtime["ok"]:
        problems.append({"ald_runtime": ald_runtime["mismatches"]})

    rulebook = rulebook_lookup("Usage_kWh CO2 NSM Load_Type", domain_id="general_manufacturing")
    filtered = filter_rulebook_hits((rulebook.get("data") or {}).get("hits") or [])
    registered = [
        tool.name
        for tool in build_langchain_tools(
            DOMAIN_RUNTIME["steel"]["domain_id"],
            visible_tools=DOMAIN_RUNTIME["steel"]["visible_tools"],
        )
    ]
    if set(registered) != set(DOMAIN_RUNTIME["steel"]["visible_tools"]):
        problems.append({"registered_tools": registered})

    report = {
        "written_gold": written,
        "steel_sha256": gold and __import__("hashlib").sha256(STEEL_PATH.read_bytes()).hexdigest(),
        "tool_agree": tool_agree,
        "steel_gold": gold,
        "task_counts": {"steel": len(steel_tasks), "ald": len(ald_tasks)},
        "retrieval": retrieval,
        "scoring": {
            key: (value if key != "period_query" else [{"id": item.get("id")} for item in value])
            for key, value in scoring.items()
        },
        "steel_runtime_ok": steel_runtime["ok"],
        "ald_runtime_ok": ald_runtime["ok"],
        "rulebook_filtered_count": len(filtered),
        "registered_tools": registered,
        "ald_execution": "blocked",
        "main_experiment": "not_started",
        "problems": problems,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "offline_preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _answer(events: list[dict[str, Any]]) -> str:
    ends = [str((event.get("data") or {}).get("text") or "") for event in events if event.get("type") == "assistant_end"]
    ends = [text for text in ends if text.strip()]
    if ends:
        return ends[-1]
    deltas = [str((event.get("data") or {}).get("text") or "") for event in events if event.get("type") == "assistant_delta"]
    return next((text for text in reversed(deltas) if text.strip()), "")


def live_steel(cell: str) -> dict[str, Any]:
    from kmx_agent.bridge import KmxDeepAgentsBridge

    task_id, condition = cell.split(":")
    tasks = {task["task_id"]: task for task in build_steel_tasks(STEEL_PATH)}
    task = tasks[task_id]
    runtime = DOMAIN_RUNTIME["steel"]
    ctx = assemble_context(condition, domain="steel", query=task["question"])
    prompt = (
        f"{ctx['text']}\n\n"
        f"Steel development task {task['task_id']}.\n"
        f"파일 경로: {STEEL_CSV}\n"
        f"{task['question']}\n"
        "각 필드는 한 줄에 field_name: value 로 쓴다.\n"
        "도구는 최대 두 번만 호출하고, 그 결과로 바로 답한다."
    )
    bridge = KmxDeepAgentsBridge(
        domain_id=runtime["domain_id"],
        model=runtime["model"],
        auto_approve=True,
        allow_fallback=False,
        timeout_s=runtime["timeout_s"],
        visible_tools=runtime["visible_tools"],
        enforce_path_gate=True,
        data_dir=RESULTS / "runtime",
    )
    bridge.build_tools = lambda _bridge=bridge: build_langchain_tools(  # type: ignore[method-assign]
        _bridge.domain_id,
        visible_tools=_bridge.visible_tools,
        enforce_path_gate=_bridge.enforce_path_gate,
        rulebook_hit_filter=filter_rulebook_hits,
    )
    started = time.perf_counter()
    exception = None
    events: list[dict[str, Any]] = []
    try:
        _thread, events = bridge.run(prompt)
    except Exception as exc:  # noqa: BLE001
        exception = f"{type(exc).__name__}: {exc}"
    answer = _answer(events)
    judged = judge_answer(answer, task["gold"]) if answer and task["gold"].get("fields") else {
        "output_accurate": False,
        "faithful": False,
    }
    row = {
        "key": cell,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "exception": exception,
        "answer": answer,
        "judged": judged,
        "passage_ids": [item.get("id") for item in ctx["passages"]],
        "tools": [
            (event.get("data") or {}).get("name")
            for event in events
            if event.get("type") == "tool_call"
        ],
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"live_{task_id}_{condition}.json").write_text(
        json.dumps(row, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-steel", default="")
    args = parser.parse_args()
    report = offline()
    print(json.dumps({"problems": report["problems"], "tool_agree": report["tool_agree"], "gold": report["steel_gold"]}, ensure_ascii=False, indent=2))
    if report["problems"]:
        return 1
    if args.live_steel:
        if args.live_steel.startswith("A"):
            print("ALD live cells are blocked until research-use approval.", file=sys.stderr)
            return 2
        row = live_steel(args.live_steel)
        print(json.dumps(row, ensure_ascii=False, indent=2))
        return 0 if not row.get("exception") else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
