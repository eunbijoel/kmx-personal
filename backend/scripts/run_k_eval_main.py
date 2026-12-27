"""Prepare the 480-cell K study. Default is preflight only.

24 tasks x 4 conditions x 5 repetitions = 480.
Does not modify eval-ext-main or eval-ext-robust.
Does not open ALD traces while research-use approval is unconfirmed.
Does not start the main experiment unless --execute is passed.

  python backend/scripts/run_k_eval_main.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.k_eval_tasks import (  # noqa: E402
    DOMAIN_RUNTIME,
    STEEL_CSV,
    build_ald_tasks,
    build_steel_tasks,
    freeze_bundle,
    k_conditions_hold_runtime_fixed,
)

RESULTS = ROOT / "data" / "agentic_layer" / "eval_results" / "eval-k-main-prep"
STEEL_PATH = ROOT / STEEL_CSV
REPETITIONS = 5


def planned_cells() -> list[dict[str, str]]:
    cells = []
    steel = build_steel_tasks(STEEL_PATH)
    ald = build_ald_tasks()
    for domain, tasks in (("steel", steel), ("ald", ald)):
        for task in tasks:
            for condition in ("K0", "K1", "K2", "K3"):
                for repetition in range(1, REPETITIONS + 1):
                    cells.append(
                        {
                            "domain": domain,
                            "task_id": task["task_id"],
                            "condition": condition,
                            "repetition": str(repetition),
                            "gold_ready": bool(task["gold"].get("fields")),
                        }
                    )
    return cells


def preflight() -> dict:
    cells = planned_cells()
    freeze = freeze_bundle(STEEL_PATH, root=ROOT)
    steel_runtime = k_conditions_hold_runtime_fixed("steel", build_steel_tasks(STEEL_PATH)[2]["question"])
    ald_runtime = k_conditions_hold_runtime_fixed("ald", build_ald_tasks()[1]["question"])
    pending = [cell["task_id"] for cell in cells if cell["domain"] == "ald" and not cell["gold_ready"]]
    report = {
        "planned_cells": len(cells),
        "steel_runtime_ok": steel_runtime["ok"],
        "ald_runtime_ok": ald_runtime["ok"],
        "ald_execution_blocked": bool(DOMAIN_RUNTIME["ald"].get("execution_blocked")),
        "ald_tasks_missing_gold": sorted(set(pending)),
        "freeze": freeze,
        "ready_to_execute": False,
        "blockers": [],
    }
    if len(cells) != 480:
        report["blockers"].append(f"planned cells {len(cells)} != 480")
    if not steel_runtime["ok"] or not ald_runtime["ok"]:
        report["blockers"].append("K runtime is not fixed")
    if pending or DOMAIN_RUNTIME["ald"].get("execution_blocked"):
        report["blockers"].append("ALD quantitative gold and execution stay pending until research-use approval")
    report["ready_to_execute"] = not report["blockers"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "preflight.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    report = preflight()
    print(json.dumps({key: report[key] for key in ("planned_cells", "ready_to_execute", "blockers", "ald_tasks_missing_gold")}, ensure_ascii=False, indent=2))
    if args.execute:
        print("Main experiment was not started. Preflight blockers remain, or execution was not authorized in this step.", file=sys.stderr)
        return 2
    return 0 if report["steel_runtime_ok"] and report["planned_cells"] == 480 else 1


if __name__ == "__main__":
    raise SystemExit(main())
