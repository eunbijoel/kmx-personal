"""Run paper experiments (native E2E, HITL, B0–B3 comparison).

Usage (from backend/):
  python scripts/run_paper_experiments.py env
  python scripts/run_paper_experiments.py e2e --repeats 5
  python scripts/run_paper_experiments.py hitl --repeats 3 --label after-fix
  python scripts/run_paper_experiments.py compare --repeats 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.environment import collect_environment  # noqa: E402
from kmx_agent.evaluation.experiments import (  # noqa: E402
    CONDITIONS,
    DEFAULT_MODEL,
    DEFAULT_RESULTS_DIR,
    rescore_report,
    run_comparison,
    run_hitl_suite,
    run_native_e2e,
)


def _progress(row: dict) -> None:
    if "case_id" in row:
        print(
            f"[hitl] {row['case_id']} rep={row['repetition']} success={row['success']} "
            f"interrupts={row['interrupt_count']} executed={row['executed_tools']} "
            f"re_requests={row['re_requests_after_reject']} t={row['execution_time_ms']}ms "
            f"reasons={row['failure_reasons']}",
            flush=True,
        )
        return
    print(
        f"[{row['condition']}] {row['domain_id']} {row['task_id']} rep={row['repetition']} "
        f"completed={row['task_completed']} native_e2e={row['native_e2e_success']} "
        f"fallback={row['used_fallback_tool_router']} tools={row['requested_tools']} "
        f"t={row['execution_time_ms']}ms reasons={row['failure_reasons']}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env")
    rs = sub.add_parser("rescore", help="recompute scores from stored events into <run_id>-rescored.json")
    rs.add_argument("run_ids", nargs="+")
    rs.add_argument("--note", required=True)
    for name in ("e2e", "hitl", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=DEFAULT_MODEL)
        p.add_argument("--repeats", type=int, default=3)
        p.add_argument("--timeout-s", type=float, default=300.0)
        if name in ("e2e", "compare"):
            p.add_argument("--no-gateway", action="store_true", help="ablation: skip the keyword policy gateway")
        if name == "e2e":
            p.add_argument("--domains", nargs="*")
        if name == "hitl":
            p.add_argument("--cases", nargs="*")
            p.add_argument("--label", default="")
        if name == "compare":
            p.add_argument("--conditions", nargs="*", choices=list(CONDITIONS))
            p.add_argument("--domains", nargs="*")
            p.add_argument("--tasks", nargs="*")
    args = parser.parse_args()

    if args.cmd == "env":
        print(json.dumps(collect_environment(DEFAULT_MODEL), ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "rescore":
        for run_id in args.run_ids:
            src = DEFAULT_RESULTS_DIR / f"{run_id}.json"
            out = rescore_report(json.loads(src.read_text(encoding="utf-8")), note=args.note)
            dst = DEFAULT_RESULTS_DIR / f"{out['run_id']}.json"
            dst.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            print(f"{run_id} -> {dst.name} rows_changed={out['rescore_rows_changed']}")
        return 0
    if args.cmd == "e2e":
        report = run_native_e2e(
            domains=args.domains,
            repeats=args.repeats,
            model=args.model,
            timeout_s=args.timeout_s,
            gateway_enabled=not args.no_gateway,
            progress=_progress,
        )
        summary = report["summary"]
    elif args.cmd == "hitl":
        report = run_hitl_suite(
            case_ids=args.cases,
            repeats=args.repeats,
            model=args.model,
            timeout_s=args.timeout_s,
            label=args.label,
            progress=_progress,
        )
        summary = report["summary"]
    else:
        report = run_comparison(
            conditions=args.conditions,
            domains=args.domains,
            task_ids=args.tasks,
            repeats=args.repeats,
            model=args.model,
            timeout_s=args.timeout_s,
            gateway_enabled=not args.no_gateway,
            progress=_progress,
        )
        summary = report["summary"]["by_condition"]
    print(json.dumps({"run_id": report["run_id"], "summary": summary}, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
