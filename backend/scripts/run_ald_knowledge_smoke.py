"""ALD K0–K3 smoke only. Does not run the 720-cell study or touch eval-ext results.

Usage (from repo root or backend/):
  python backend/scripts/build_ald_eval_dataset.py
  python backend/scripts/run_ald_knowledge_smoke.py --offline
  python backend/scripts/run_ald_knowledge_smoke.py --only A3:K3:1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.ald_tasks import VISIBLE_TOOLS, build_tasks, condition_snapshot  # noqa: E402
from kmx_agent.evaluation.knowledge_study import (  # noqa: E402
    POLICY_SENTENCE,
    assemble_context,
    filter_rulebook_hits,
    judge_answer,
)
from kmx_agent.tools.registry import build_langchain_tools  # noqa: E402
from kmx_agent.tools.rulebook_lookup import rulebook_lookup  # noqa: E402
from kmx_agent.tools.summarize_quality import summarize_quality  # noqa: E402
from kmx_agent.tools.trace_stats import setpoint_deviation, trace_step_summary  # noqa: E402

EVAL_CSV = ROOT / "data" / "agentic_layer" / "samples" / "ald_trace_eval.csv"
ANOMALY_CSV = ROOT / "data" / "agentic_layer" / "samples" / "ald_trace_eval_anomaly.csv"
RESULTS = ROOT / "data" / "agentic_layer" / "eval_results" / "eval-k-ald-smoke"
MODEL = "gemma4:31b"
RUNTIME_DOMAIN = "semiconductor_ald"
TIMEOUT_S = 180.0


def _seed(repetition: int, task_id: str) -> int:
    digest = hashlib.sha256(f"kmx-ald-k|{repetition}|{task_id}".encode()).hexdigest()
    return int(digest[:8], 16) % (2**31 - 1)


def offline_checks(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    snapshots = {
        condition: condition_snapshot(condition, "TempAct_C DEPO1 VG11 Step ID 116")
        for condition in ("K0", "K1", "K2", "K3")
    }
    tool_checks = []
    for task in tasks:
        path = task["file"]
        if task["task_id"] == "A2":
            payload = summarize_quality(path)
            data = payload.get("data") or {}
            gold = task["gold"]["fields"]
            tool_checks.append(
                {
                    "task_id": task["task_id"],
                    "ok": payload.get("ok"),
                    "matches": {key: data.get(key) == gold[key] for key in gold},
                }
            )
        elif task["task_id"] == "A3":
            payload = setpoint_deviation(path, "116", "C")
            data = payload.get("data") or {}
            gold = task["gold"]["fields"]
            tool_checks.append(
                {
                    "task_id": task["task_id"],
                    "ok": payload.get("ok"),
                    "matches": {key: data.get(key) == gold[key] for key in gold},
                }
            )
        elif task["task_id"] == "A4":
            payload = trace_step_summary(path, "116", "VG11")
            data = payload.get("data") or {}
            gold = task["gold"]["fields"]
            tool_checks.append(
                {
                    "task_id": task["task_id"],
                    "ok": payload.get("ok"),
                    "matches": {key: data.get(key) == gold[key] for key in gold},
                }
            )
        elif task["task_id"] == "A5":
            payload = setpoint_deviation(path, "116", "C", abs_threshold=5.0)
            data = payload.get("data") or {}
            gold = task["gold"]["fields"]
            tool_checks.append(
                {
                    "task_id": task["task_id"],
                    "ok": payload.get("ok"),
                    "matches": {
                        "mean_abs_deviation": data.get("mean_abs_deviation") == gold["mean_abs_deviation"],
                        "threshold_exceed_count": data.get("threshold_exceed_count")
                        == gold["threshold_exceed_count"],
                    },
                }
            )
        else:
            tool_checks.append({"task_id": task["task_id"], "ok": True, "matches": {}})

    # K-condition prompt differences
    diffs = {
        "K0_has_procedure": "Domain procedure" in snapshots["K0"]["system_context_text"],
        "K1_has_procedure": "Domain procedure" in snapshots["K1"]["system_context_text"],
        "K2_has_retrieval": bool(snapshots["K2"]["retrieved_study_passages"]),
        "K3_has_both": (
            "Domain procedure" in snapshots["K3"]["system_context_text"]
            and bool(snapshots["K3"]["retrieved_study_passages"])
        ),
        "tools_identical": all(
            snapshots[condition]["visible_tools"] == VISIBLE_TOOLS for condition in snapshots
        ),
    }
    rulebook = rulebook_lookup("TempAct_C DEPO1", domain_id=RUNTIME_DOMAIN)
    filtered = filter_rulebook_hits((rulebook.get("data") or {}).get("hits") or [])
    harness = {
        "omission": judge_answer("count: 3", {"fields": {"count": 3, "mean": 1.2}, "must_not_claim": []}),
        "good": judge_answer(
            "count: 3 mean: 1.2",
            {"fields": {"count": 3, "mean": 1.2}, "must_not_claim": ["film thickness"]},
        ),
    }
    registered = [tool.name for tool in build_langchain_tools(RUNTIME_DOMAIN, visible_tools=VISIBLE_TOOLS)]
    problems = []
    for item in tool_checks:
        if item.get("ok") is False or (item.get("matches") and not all(item["matches"].values())):
            problems.append(item)
    if diffs["K0_has_procedure"] or not diffs["K1_has_procedure"] or not diffs["K2_has_retrieval"] or not diffs["K3_has_both"]:
        problems.append({"condition_diff": diffs})
    if not diffs["tools_identical"]:
        problems.append({"tools": "visible tools differ across K conditions"})
    if harness["omission"]["output_accurate"] or not harness["good"]["output_accurate"]:
        problems.append({"harness": harness})
    return {
        "tasks": [{"task_id": t["task_id"], "kind": t["kind"], "file": t["file"]} for t in tasks],
        "condition_snapshots": snapshots,
        "tool_checks": tool_checks,
        "condition_diffs": diffs,
        "registered_tools": registered,
        "rulebook_filtered_count": len(filtered),
        "policy_sentence": POLICY_SENTENCE,
        "harness": harness,
        "problems": problems,
    }


def _answer(events: list[dict[str, Any]]) -> str:
    ends = [str((event.get("data") or {}).get("text") or "") for event in events if event.get("type") == "assistant_end"]
    ends = [text for text in ends if text.strip()]
    if ends:
        return ends[-1]
    deltas = [str((event.get("data") or {}).get("text") or "") for event in events if event.get("type") == "assistant_delta"]
    deltas = [text for text in deltas if text.strip()]
    return deltas[-1] if deltas else ""


def _tools(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = [event for event in events if event.get("type") == "tool_call"]
    results = [event for event in events if event.get("type") == "tool_result"]
    out = []
    for index, call in enumerate(calls):
        data = call.get("data") or {}
        result = (results[index].get("data") or {}) if index < len(results) else {}
        out.append({"name": data.get("name"), "ok": result.get("ok")})
    return out


def run_live(tasks: list[dict[str, Any]], only: set[str] | None) -> dict[str, Any]:
    from kmx_agent.bridge import KmxDeepAgentsBridge

    RESULTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for repetition in (1,):
        for task in tasks:
            for condition in ("K0", "K1", "K2", "K3"):
                key = f"{task['task_id']}:{condition}:{repetition}"
                if only and key not in only and f"{task['task_id']}:{condition}" not in only:
                    continue
                ctx = assemble_context(condition, domain="ald", query=task["question"])
                prompt = (
                    f"{ctx['text']}\n\n"
                    f"ALD smoke task {task['task_id']}.\n"
                    f"파일 경로: {task['file']}\n"
                    f"{task['question']}\n"
                    "각 필드는 한 줄에 field_name: value 로 쓴다.\n"
                    "도구는 최대 두 번만 호출하고, 그 결과로 바로 답한다."
                )
                bridge = KmxDeepAgentsBridge(
                    domain_id=RUNTIME_DOMAIN,
                    model=MODEL,
                    auto_approve=True,
                    allow_fallback=False,
                    timeout_s=TIMEOUT_S,
                    visible_tools=VISIBLE_TOOLS,
                    enforce_path_gate=True,
                    seed=_seed(repetition, task["task_id"]),
                    data_dir=RESULTS / "runtime",
                )
                # Keep study facts out of rulebook leakage path.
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
                tools = _tools(events)
                judged = judge_answer(answer, task["gold"]) if answer else {
                    "output_accurate": False,
                    "faithful": False,
                    "missing_fields": list(task["gold"]["fields"]),
                    "mismatched_fields": [],
                    "banned_claims": [],
                }
                row = {
                    "key": key,
                    "task_id": task["task_id"],
                    "condition": condition,
                    "repetition": repetition,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "exception": exception,
                    "answer": answer,
                    "tools": tools,
                    "judged": judged,
                    "context_flags": {
                        "procedural": ctx["domain_prompt"],
                        "retrieval": ctx["retrieval"],
                        "passages": len(ctx["passages"]),
                    },
                }
                rows.append(row)
                print(json.dumps({"key": key, "accurate": judged["output_accurate"], "faithful": judged["faithful"], "exception": exception}, ensure_ascii=False))
    out = {"model": MODEL, "domain": RUNTIME_DOMAIN, "visible_tools": VISIBLE_TOOLS, "rows": rows}
    (RESULTS / "smoke_rows.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    if not EVAL_CSV.is_file() or not ANOMALY_CSV.is_file():
        print("Missing eval CSVs. Run: python backend/scripts/build_ald_eval_dataset.py", file=sys.stderr)
        return 2
    tasks = build_tasks(eval_csv=EVAL_CSV, anomaly_csv=ANOMALY_CSV)
    RESULTS.mkdir(parents=True, exist_ok=True)
    offline = offline_checks(tasks)
    (RESULTS / "offline_preflight.json").write_text(json.dumps(offline, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"offline_problems": offline["problems"], "condition_diffs": offline["condition_diffs"]}, indent=2))
    if offline["problems"]:
        return 1
    if args.offline:
        return 0
    only = set(args.only) if args.only else None
    live = run_live(tasks, only)
    failed = [row for row in live["rows"] if row.get("exception")]
    print(json.dumps({"live_rows": len(live["rows"]), "exceptions": len(failed)}, indent=2))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
