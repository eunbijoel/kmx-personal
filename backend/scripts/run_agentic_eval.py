"""Run Agentic Layer evaluation harness and print summary paths.

Usage (from backend/):
  python scripts/run_agentic_eval.py
  python scripts/run_agentic_eval.py --selection-only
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

from kmx_agent.evaluation.harness import (  # noqa: E402
    run_comparative_evaluation,
    run_full_evaluation,
    run_model_tool_probe,
    run_selection_benchmark,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    if args.selection_only:
        report = {"selection": run_selection_benchmark(), "live": None, "hitl": None}
    elif args.probe_only:
        report = {"probe": run_model_tool_probe(), "summary": None}
    elif args.compare_only:
        report = run_comparative_evaluation()
    else:
        report = run_full_evaluation(include_live=True)
    summary = report.get("summary") or {
        "selection_run_id": (report.get("selection") or {}).get("run_id"),
        "probe_run_id": (report.get("probe") or {}).get("run_id"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results_dir={ROOT / 'data' / 'agentic_layer' / 'eval_results'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
