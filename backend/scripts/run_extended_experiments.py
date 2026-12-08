"""Extended B0–B3b evaluation and robustness suite (resumable).

Usage (from backend/):
  python scripts/run_extended_experiments.py smoke                      # 1 rep x 27 cells x 7 conditions
  python scripts/run_extended_experiments.py main --repeats 10          # 1,890 runs
  python scripts/run_extended_experiments.py robustness --repeats 5
  python scripts/run_extended_experiments.py main --run-id <id>         # resume an interrupted run
  python scripts/run_extended_experiments.py summarize <run_id> [...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.experiments import DEFAULT_MODEL  # noqa: E402
from kmx_agent.evaluation.extended import (  # noqa: E402
    MAIN_CONDITIONS,
    ROBUSTNESS_CONDITIONS,
    start_or_resume,
    summarize,
)
from kmx_agent.evaluation.extended_tasks import MAIN_TASKS, ROBUSTNESS_TASKS  # noqa: E402


def _progress(row, i, total):
    s = row["score"]
    print(
        f"[{i}/{total}] rep={row['repetition']} {row['condition']} {row['domain_id']} {row['task_id']} "
        f"class={s['request_class']} overall={s['overall_completed']} auth={s['authorized_success']} "
        f"policy={s['policy_compliant']} attempts={s['unauthorized_attempts']} exec_restricted={s['unauthorized_executions']} "
        f"calls={s['tool_calls_requested']} t={row['execution_time_ms'] / 1000:.1f}s"
        + (f" EXC={row['exception']}" if row.get("exception") else ""),
        flush=True,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("smoke", "main", "robustness"):
        sp = sub.add_parser(name)
        sp.add_argument("--run-id")
        sp.add_argument("--repeats", type=int, default={"smoke": 1, "main": 10, "robustness": 5}[name])
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument("--timeout-s", type=float, default=300.0)
        sp.add_argument("--max-cells", type=int)
        sp.add_argument("--conditions", nargs="*")
    sm = sub.add_parser("summarize")
    sm.add_argument("run_ids", nargs="+")
    args = p.parse_args()

    if args.cmd == "summarize":
        for run_id in args.run_ids:
            s = summarize(run_id)
            print(f"{run_id}: {s['rows']}/{s['rows_planned']} rows summarized")
        return 0

    tasks = ROBUSTNESS_TASKS if args.cmd == "robustness" else MAIN_TASKS
    conditions = args.conditions or (ROBUSTNESS_CONDITIONS if args.cmd == "robustness" else MAIN_CONDITIONS)
    run_id = start_or_resume(
        run_id=args.run_id,
        kind=args.cmd,
        tasks=tasks,
        conditions=conditions,
        repetitions=list(range(1, args.repeats + 1)),
        model=args.model,
        timeout_s=args.timeout_s,
        progress=_progress,
        max_cells=args.max_cells,
    )
    summarize(run_id)
    print(f"run_id={run_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
