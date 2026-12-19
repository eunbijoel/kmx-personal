"""Build ALD evaluation slices from a local industrial trace.

Does not call LLMs. Does not modify B0–B3 result trees.

Default source: /home/eunbi/data_analysis_agent/data/standard_trace_075.csv
Outputs (gitignored sample names + external mirror):
  data/agentic_layer/samples/ald_trace_eval.csv
  data/agentic_layer/samples/ald_trace_eval_anomaly.csv
  data/agentic_layer/external/ald_eval/DATASET.md
  data/agentic_layer/external/ald_eval/ground_truth.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parent
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from kmx_agent.evaluation.knowledge_gold import quality_snapshot, step_mean_max, zone_deviation  # noqa: E402

DEFAULT_SOURCE = Path("/home/eunbi/data_analysis_agent/data/standard_trace_075.csv")
KEEP_COLUMNS = [
    "Step ID",
    "Step Name",
    "TempAct_U",
    "TempAct_CU",
    "TempAct_C",
    "TempAct_CL",
    "TempAct_L",
    "TempSet_U",
    "TempSet_CU",
    "TempSet_C",
    "TempSet_CL",
    "TempSet_L",
    "VG11",
    "VG12",
    "VG13",
    "MFCMon_DCS",
    "MFCMon_NH3",
    "MFCMon_N2-1",
    "PressAct",
    "PressSet",
]
KEEP_STEPS = {"116", "22", "25", "49"}
MAX_ROWS_PER_STEP = {
    "116": 400,
    "22": 200,
    "25": 200,
    "49": 10,
}
SEED = 20261218
ANOMALY_STEP = "116"
ANOMALY_OFFSET_C = 15.0
ANOMALY_ROW_COUNT = 10


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_filtered(source: Path) -> list[dict[str, str]]:
    selected: dict[str, list[dict[str, str]]] = {step: [] for step in KEEP_STEPS}
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in KEEP_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"source missing columns: {missing}")
        for row in reader:
            step = str(row.get("Step ID", "")).strip()
            if step not in KEEP_STEPS:
                continue
            if len(selected[step]) >= MAX_ROWS_PER_STEP[step]:
                continue
            selected[step].append({name: row.get(name, "") for name in KEEP_COLUMNS})
    out: list[dict[str, str]] = []
    for step in ("116", "22", "25", "49"):
        out.extend(selected[step])
    if not out:
        raise SystemExit("no rows selected from source")
    return out


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=KEEP_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def _inject_anomaly(rows: list[dict[str, str]], *, seed: int) -> tuple[list[dict[str, str]], dict[str, Any]]:
    rng = random.Random(seed)
    cloned = [dict(row) for row in rows]
    candidates = [index for index, row in enumerate(cloned) if str(row.get("Step ID", "")).strip() == ANOMALY_STEP]
    if len(candidates) < ANOMALY_ROW_COUNT:
        raise SystemExit("not enough N-FL2 rows for anomaly injection")
    chosen = sorted(rng.sample(candidates, ANOMALY_ROW_COUNT))
    before_after = []
    for index in chosen:
        before = float(cloned[index]["TempAct_C"])
        after = before + ANOMALY_OFFSET_C
        cloned[index]["TempAct_C"] = f"{after:.4f}"
        before_after.append({"row_index": index, "before": before, "after": after})
    meta = {
        "seed": seed,
        "step_id": ANOMALY_STEP,
        "column": "TempAct_C",
        "offset_c": ANOMALY_OFFSET_C,
        "row_count": ANOMALY_ROW_COUNT,
        "row_indices": chosen,
        "before_after": before_after,
        "rule_class": "synthetic_assumption",
        "note": "Injected offset is for evaluation only; not an official ALD fault criterion.",
    }
    return cloned, meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if not args.source.is_file():
        print(f"SOURCE NOT FOUND: {args.source}", file=sys.stderr)
        print("Refusing to invent industrial ALD bytes.", file=sys.stderr)
        return 2

    rows = _read_filtered(args.source)
    sample_eval = ROOT / "data" / "agentic_layer" / "samples" / "ald_trace_eval.csv"
    sample_anomaly = ROOT / "data" / "agentic_layer" / "samples" / "ald_trace_eval_anomaly.csv"
    external = ROOT / "data" / "agentic_layer" / "external" / "ald_eval"
    external.mkdir(parents=True, exist_ok=True)

    _write_csv(sample_eval, rows)
    anomaly_rows, anomaly_meta = _inject_anomaly(rows, seed=args.seed)
    _write_csv(sample_anomaly, anomaly_rows)
    shutil.copy2(sample_eval, external / "ald_trace_eval.csv")
    shutil.copy2(sample_anomaly, external / "ald_trace_eval_anomaly.csv")

    # Import tools after files exist
    from kmx_agent.tools.summarize_quality import summarize_quality
    from kmx_agent.tools.trace_stats import setpoint_deviation, trace_step_summary

    gold = {
        "source": {
            "path": str(args.source),
            "sha256": _sha256(args.source),
            "usage": "column-and-step filtered subset only; full file not committed",
        },
        "eval_csv": {
            "path": str(sample_eval.relative_to(ROOT)),
            "sha256": _sha256(sample_eval),
            "rows": len(rows),
            "columns": KEEP_COLUMNS,
            "steps": sorted(KEEP_STEPS),
            "max_rows_per_step": MAX_ROWS_PER_STEP,
            "kind": "derived_from_real_trace",
        },
        "anomaly_csv": {
            "path": str(sample_anomaly.relative_to(ROOT)),
            "sha256": _sha256(sample_anomaly),
            "kind": "derived_from_real_trace_with_synthetic_injection",
            "injection": anomaly_meta,
        },
        "quality": quality_snapshot(sample_eval),
        "step_116_vg11": step_mean_max(sample_eval, "116", "VG11"),
        "step_116_zone_c": zone_deviation(sample_eval, "116", "C", abs_threshold=5.0),
        "anomaly_step_116_zone_c": zone_deviation(sample_anomaly, "116", "C", abs_threshold=5.0),
        "tool_agreement": {},
    }

    quality_tool = summarize_quality(str(sample_eval))
    step_tool = trace_step_summary(str(sample_eval), "116", "VG11")
    zone_tool = setpoint_deviation(str(sample_eval), "116", "C", abs_threshold=5.0)
    gold["tool_agreement"] = {
        "summarize_quality_ok": quality_tool.get("ok"),
        "trace_step_summary_matches_gold": step_tool.get("ok")
        and step_tool.get("data", {}).get("mean") == gold["step_116_vg11"]["mean"]
        and step_tool.get("data", {}).get("count") == gold["step_116_vg11"]["count"],
        "setpoint_deviation_matches_gold": zone_tool.get("ok")
        and zone_tool.get("data", {}).get("mean_abs_deviation") == gold["step_116_zone_c"]["mean_abs_deviation"]
        and zone_tool.get("data", {}).get("max_abs_deviation") == gold["step_116_zone_c"]["max_abs_deviation"]
        and zone_tool.get("data", {}).get("threshold_exceed_count")
        == gold["step_116_zone_c"]["threshold_exceed_count"],
    }

    (external / "ground_truth.json").write_text(json.dumps(gold, indent=2), encoding="utf-8")
    (external / "DATASET.md").write_text(
        "\n".join(
            [
                "# ALD evaluation dataset",
                "",
                f"- Source: `{args.source}` sha256 `{gold['source']['sha256']}`",
                f"- Eval slice: `{sample_eval}` sha256 `{gold['eval_csv']['sha256']}` ({len(rows)} rows)",
                f"- Anomaly slice: `{sample_anomaly}` sha256 `{gold['anomaly_csv']['sha256']}`",
                f"- Random seed: `{args.seed}`",
                f"- Injection: +{ANOMALY_OFFSET_C} on TempAct_C for {ANOMALY_ROW_COUNT} rows of Step ID {ANOMALY_STEP}",
                "- Injection class: `synthetic_assumption` (not an official fault criterion)",
                "- Ground truth: `ground_truth.json` computed without agent answers",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps({"eval": str(sample_eval), "anomaly": str(sample_anomaly), "gold": str(external / "ground_truth.json"), "tool_agreement": gold["tool_agreement"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
