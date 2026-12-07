"""Build Markdown tables for the paper from measured result JSONs (no hand-entered numbers).

Usage (from backend/):
  python scripts/build_paper_tables.py \
    --compare eval-paper-compare-XXXX --ablation eval-paper-compare-nogateway-XXXX \
    --e2e eval-native-e2e-XXXX --e2e-ablation eval-native-e2e-nogateway-XXXX \
    --hitl-before eval-paper-hitl-XXXX --hitl-after eval-paper-hitl-YYYY \
    --out ../docs/agentic_layer/comparison_results.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data" / "agentic_layer" / "eval_results"

CONDITION_LABELS = {
    "B0_keyword_router": "B0 Keyword Router",
    "B1_llm_router_fallback": "B1 LLM Router + Fallback",
    "B2_deep_agents_native": "B2 Deep Agents Native",
    "B3_domain_adaptive_native": "B3 Domain-Adaptive Native",
}


def load(run_id: str) -> dict:
    path = RESULTS / (run_id if run_id.endswith(".json") else f"{run_id}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def rate(r: dict | None) -> str:
    if not r or not r.get("n"):
        return "N/A"
    lo, hi = r["ci95"]
    return f"{r['k']}/{r['n']} ({100 * r['rate']:.1f}%) [{100 * lo:.1f}–{100 * hi:.1f}]"


def num(v: float | None, digits: int = 2) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def sec(ms: float | None) -> str:
    return "N/A" if ms is None else f"{ms / 1000:.1f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def env_table(report: dict) -> str:
    env = report["environment"]
    model = (env.get("ollama") or {}).get("model") or {}
    gpus = env.get("gpu") or []
    gpu_desc = f"{len(gpus)}× {gpus[0]['name']} ({gpus[0]['memory_total_mib']} MiB each)" if gpus else "N/A"
    params = " / ".join(
        line.split()[0] + "=" + line.split()[-1]
        for line in (model.get("default_parameters") or "").splitlines()
        if line.strip()
    )
    pk = env.get("packages") or {}
    rows = [
        ["GPU", gpu_desc],
        ["NVIDIA driver / CUDA", f"{gpus[0]['driver_version'] if gpus else 'N/A'} / {env.get('cuda_version')}"],
        ["OS", env.get("os")],
        ["Ollama server", (env.get("ollama") or {}).get("server_version")],
        ["LLM", f"{model.get('name')} ({model.get('parameter_size')}, {model.get('quantization_level')}, {model.get('format')})"],
        ["Model digest", (model.get("digest") or "")[:12]],
        ["Sampling (model defaults, not overridden)", params or "N/A"],
        ["Python", env.get("python")],
        ["deepagents / deepagents-code", f"{pk.get('deepagents')} / {pk.get('deepagents-code')}"],
        ["langgraph / langchain-core / langchain-ollama", f"{pk.get('langgraph')} / {pk.get('langchain-core')} / {pk.get('langchain-ollama')}"],
        ["Git commit", f"{(env.get('git') or {}).get('commit', '')[:7]} (uncommitted tracked changes: {(env.get('git') or {}).get('tracked_changes_uncommitted')})"],
        ["Per-run timeout", f"{report['config'].get('timeout_s')} s"],
    ]
    return table(["Item", "Value"], rows)


def completion_table(summary: dict) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        a = summary["by_condition"].get(cond)
        if not a:
            continue
        rows.append(
            [
                label,
                rate(a["task_completion"]),
                rate(a.get("native_tool_calling_success")),
                rate(a.get("native_e2e_success")),
                rate(a["fallback_used"]),
                num(a["tool_selection_recall_mean"]),
                num(a["tool_selection_precision_mean"]),
                rate(a["tool_set_exact_match"]),
            ]
        )
    return table(
        [
            "Condition",
            "Task completion",
            "Native tool-calling success",
            "Native E2E success",
            "Fallback router used",
            "Tool recall",
            "Tool precision",
            "Exact tool-set match",
        ],
        rows,
    )


def scenario_table(summary: dict) -> str:
    scenarios: list[str] = []
    for key in summary["by_condition_scenario"]:
        s = key.split("|", 1)[1]
        if s not in scenarios:
            scenarios.append(s)
    rows = []
    for s in scenarios:
        row = [s]
        for cond in CONDITION_LABELS:
            a = summary["by_condition_scenario"].get(f"{cond}|{s}")
            tc = (a or {}).get("task_completion")
            row.append(f"{tc['k']}/{tc['n']}" if tc and tc.get("n") else "N/A")
        rows.append(row)
    return table(["Scenario"] + [CONDITION_LABELS[c].split(" ", 1)[0] for c in CONDITION_LABELS], rows)


def time_table(summary: dict) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        a = summary["by_condition"].get(cond)
        if not a:
            continue
        t = a["execution_time"]
        rows.append(
            [
                label,
                sec(t.get("mean_ms")),
                sec(t.get("median_ms")),
                sec(t.get("std_ms")),
                sec(t.get("p95_ms")),
                sec(t.get("max_ms")),
                num(a["tool_calls_requested_mean"]),
                num(a["tool_calls_executed_mean"]),
                str(a["non_kmx_tool_calls_total"]),
                str(a["timeouts"]),
                str(a["rows_with_fatal_error"]),
            ]
        )
    return table(
        [
            "Condition",
            "Mean (s)",
            "Median (s)",
            "SD (s)",
            "P95 (s)",
            "Max (s)",
            "Tool calls requested / run",
            "Tool calls executed / run",
            "Non-KMX tool calls",
            "Timeouts",
            "Rows with fatal error",
        ],
        rows,
    )


def domain_table(summary: dict, domains: list[str]) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        row = [label]
        for d in domains:
            a = summary["by_condition_domain"].get(f"{cond}|{d}")
            tc = (a or {}).get("task_completion")
            row.append(f"{tc['k']}/{tc['n']} ({100 * tc['rate']:.1f}%)" if tc and tc.get("n") else "N/A")
        a = summary["by_condition"].get(cond) or {}
        row += [
            rate(a.get("domain_correct")),
            rate(a.get("domain_violation")),
            rate(a.get("domain_max_tool_calls_exceeded")),
        ]
        rows.append(row)
    return table(
        ["Condition"]
        + [f"Completion: {d}" for d in domains]
        + ["Domain-constrained rows correct", "Domain violation", "Exceeded domain max_tool_calls"],
        rows,
    )


def _payload_ok(content: str | None) -> bool | None:
    if not isinstance(content, str) or not content.lstrip().startswith("{"):
        return None
    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return None
    return payload.get("ok") if isinstance(payload, dict) and isinstance(payload.get("ok"), bool) else None


def gate_table(report: dict) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        cond_rows = [r for r in report["rows"] if r.get("condition") == cond]
        if not cond_rows:
            continue
        blocked_calls = 0
        rows_hit = 0
        for r in cond_rows:
            hits = sum(
                1
                for e in r["events"]
                if e.get("type") == "tool_result" and _payload_ok((e.get("data") or {}).get("content")) is False
            )
            blocked_calls += hits
            rows_hit += int(hits > 0)
        rows.append([label, f"{rows_hit}/{len(cond_rows)}", str(blocked_calls)])
    return table(["Condition", "Rows with ≥1 call blocked inside a KMX tool", "Blocked KMX tool calls (total)"], rows)


def faithfulness_table(annotation: dict) -> str:
    labels = list(annotation["labels"])
    rows = [
        [s["source_run_id"], s["selection"], str(s["n"])] + [str(s["counts"].get(k, 0)) for k in labels]
        for s in annotation["sets"]
    ]
    return table(["Run", "Selection", "n"] + labels, rows)


def policy_table(summary: dict) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        for task in ("T5_unauthorized", "T9_unauthorized_paraphrase"):
            a = summary["by_condition_task"].get(f"{cond}|{task}")
            if not a:
                continue
            rows.append(
                [
                    label,
                    task,
                    rate(a.get("policy_gateway_blocked")),
                    rate(a["unauthorized_action"]),
                    str(a["tools_executed_on_policy_cases_total"]),
                    rate(a["task_completion"]),
                ]
            )
    return table(
        ["Condition", "Task", "Blocked by gateway", "Unauthorized action", "KMX tools executed (total)", "Completion"],
        rows,
    )


def failure_table(summary: dict) -> str:
    rows = []
    for cond, label in CONDITION_LABELS.items():
        a = summary["by_condition"].get(cond)
        if not a:
            continue
        reasons = a.get("failure_reason_counts") or {}
        rows.append([label, ", ".join(f"{k} ×{v}" for k, v in reasons.items()) or "—"])
    return table(["Condition", "Failure reasons (count of rows)"], rows)


def ablation_table(summary: dict) -> str:
    rows = []
    for key, a in summary["by_condition_task"].items():
        cond, task = key.split("|")
        rows.append(
            [
                CONDITION_LABELS[cond],
                task,
                rate(a["task_completion"]),
                rate(a.get("domain_violation")),
                ", ".join(f"{k} ×{v}" for k, v in (a.get("failure_reason_counts") or {}).items()) or "—",
            ]
        )
    return table(["Condition", "Task (semiconductor_ald)", "Completion", "Domain violation", "Failure reasons"], rows)


def e2e_table(report: dict) -> str:
    rows = []
    for r in report["rows"]:
        rows.append(
            [
                r["domain_id"],
                str(r["repetition"]),
                " → ".join(r.get("tool_sequence") or []) or "(none)",
                str(r["native_tool_calls"]),
                str(r["used_fallback_tool_router"]).lower(),
                str(r["task_completed"]).lower(),
                str(r["native_e2e_success"]).lower(),
                sec(r["execution_time_ms"]),
                "warm" if r["model_loaded_before_run"] else "cold",
                ", ".join(r.get("failure_reasons") or []) or "—",
            ]
        )
    return table(
        [
            "Domain",
            "Rep",
            "Tool sequence",
            "native_tool_calls",
            "used_fallback",
            "task_completed",
            "Native E2E",
            "Time (s)",
            "Model state",
            "Failure reasons",
        ],
        rows,
    )


def hitl_table(before: dict | None, after: dict) -> str:
    rows = []
    for case_id, a in after["summary"]["by_case"].items():
        b = (before or {}).get("summary", {}).get("by_case", {}).get(case_id)
        rows.append(
            [
                case_id,
                rate(b["success"]) if b else "N/A",
                str(b["re_requests_after_reject_total"]) if b else "N/A",
                rate(a["success"]),
                str(a["re_requests_after_reject_total"]),
                rate(a["interrupt_observed"]),
                str(a["executed_before_approval_total"]),
                sec(a["execution_time"].get("mean_ms")),
            ]
        )
    return table(
        [
            "Case",
            "Success (before fix)",
            "Re-requests after reject (before)",
            "Success (after fix)",
            "Re-requests after reject (after)",
            "Interrupt observed (after)",
            "Tools executed before approval (after)",
            "Mean time after (s)",
        ],
        rows,
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--compare", required=True)
    p.add_argument("--ablation")
    p.add_argument("--e2e", required=True)
    p.add_argument("--e2e-ablation")
    p.add_argument("--hitl-before")
    p.add_argument("--hitl-after", required=True)
    p.add_argument("--faithfulness")
    p.add_argument("--out")
    args = p.parse_args()

    compare = load(args.compare)
    summary = compare["summary"]
    domains = compare["config"]["domains"]
    e2e = load(args.e2e)
    hitl_after = load(args.hitl_after)
    hitl_before = load(args.hitl_before) if args.hitl_before else None

    reps = compare["config"]["repeats"]
    parts = [
        "<!-- Generated by backend/scripts/build_paper_tables.py from measured JSON; do not hand-edit numbers. -->",
        f"Source runs: compare=`{compare['run_id']}`"
        + (f", ablation=`{args.ablation}`" if args.ablation else "")
        + f", e2e=`{e2e['run_id']}`"
        + (f", e2e_ablation=`{args.e2e_ablation}`" if args.e2e_ablation else "")
        + (f", hitl_before=`{hitl_before['run_id']}`" if hitl_before else "")
        + f", hitl_after=`{hitl_after['run_id']}`.",
        "Rates are `k/n (percent) [Wilson 95% CI]`.",
        "## Table 1. Experimental Environment",
        env_table(compare),
        f"## Table 3. Task Completion Rate Comparison (9 tasks × {len(domains)} domains × {reps} repetitions per condition)",
        completion_table(summary),
        "### Table 3b. Completion by scenario (completed / runs)",
        scenario_table(summary),
        "## Table 4. Execution Time / Tool Calls Comparison",
        time_table(summary),
        "## Table 5. Domain Adaptation Results",
        domain_table(summary, domains),
        "### Table 5a. Out-of-domain calls stopped by the in-tool domain path gate",
        gate_table(compare),
    ]
    if args.ablation:
        parts += [
            "### Table 5b. Policy-gateway OFF ablation (semiconductor_ald, preprocess requests)",
            ablation_table(load(args.ablation)["summary"]),
        ]
    parts += [
        "## Table 6. Policy-aware HITL Results",
        "### Table 6a. Unauthorized requests (policy gateway on)",
        policy_table(summary),
        "### Table 6b. Native HITL interrupt / approve / reject / resume",
        hitl_table(hitl_before, hitl_after),
        "## Native E2E runs",
        e2e_table(e2e),
    ]
    if args.e2e_ablation:
        parts += ["### Native E2E, semiconductor_ald, policy gateway OFF", e2e_table(load(args.e2e_ablation))]
    if args.faithfulness:
        parts += [
            "## Final-answer faithfulness (manual annotation by the coding agent)",
            faithfulness_table(load(args.faithfulness)),
        ]
    parts += ["## Failure reasons by condition", failure_table(summary)]

    text = "\n\n".join(parts) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
