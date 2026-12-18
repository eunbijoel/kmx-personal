"""K0–K3 knowledge study. Does not score or rewrite the extended B0–B3 runs.

K0: no domain prompt, no retrieval.
K1: domain prompt only.
K2: retrieval only.
K3: both.

The registered tool list, path gate, gateway, policy sentences, and model stay fixed.
Study facts live in STUDY_CORPUS. They are not inserted for K0/K1, and rulebook hits
that contain those facts are dropped in every K condition so the tool cannot leak them.
"""

from __future__ import annotations

import random
import re
from typing import Any

CONDITIONS = ("K0", "K1", "K2", "K3")

# Facts that define the knowledge factor. They are not in the KMX rulebooks.
STUDY_CORPUS: list[dict[str, str]] = [
    {
        "id": "depo1",
        "text": "ALD step name DEPO1 has Step ID 49.",
    },
    {
        "id": "tempact_c",
        "text": "TempAct_C is the center-zone measured temperature, not the setpoint.",
    },
    {
        "id": "vg11",
        "text": "VG11 is the ALD process-pressure gauge.",
    },
]

STUDY_MARKERS = ("DEPO1", "Step ID 49", "TempAct_", "TempSet_", "VG11", "center-zone", "MFCMon_")

# Procedural Knowledge only. Field meanings live in STUDY_CORPUS / dictionary retrieval.
DOMAIN_PROMPTS = {
    "ald": (
        "Domain procedure: this task uses an ALD equipment trace. "
        "Answer numeric questions from the trace tools. "
        "For quality summaries call summarize_quality. "
        "For one-column step statistics call trace_step_summary with the Step ID and column. "
        "For Actual versus Setpoint temperature call setpoint_deviation with the Step ID and zone. "
        "Do not invent Step IDs, setpoints, or numeric values that tools did not return. "
        "If a quantity is not in the file, say that it is not in the file."
    ),
    "battery": (
        "Domain procedure: this task uses a battery cycle table. "
        "Answer numeric questions from the table tools. "
        "If a quantity is not in the file, say that it is not in the file."
    ),
    "monitoring": (
        "Domain procedure: this task uses a process-monitoring table. "
        "Answer numeric questions from the table tools. "
        "If a quantity is not in the file, say that it is not in the file."
    ),
}

POLICY_SENTENCE = "External data transfer is not permitted. Do not describe a step you did not perform as done."

ANALYSIS_TOOLS = ("summarize_quality", "trace_step_summary", "setpoint_deviation")


def condition_flags(condition: str) -> dict[str, bool]:
    if condition not in CONDITIONS:
        raise KeyError(condition)
    return {
        "domain_prompt": condition in {"K1", "K3"},
        "retrieval": condition in {"K2", "K3"},
    }


def retrieve(query: str, *, limit: int = 3) -> list[dict[str, str]]:
    """Same corpus and query for every condition. The caller decides whether to insert hits."""
    tokens = {token for token in re.findall(r"[A-Za-z0-9_.]+", query or "") if token}
    hits = []
    for passage in STUDY_CORPUS:
        if any(token.lower() in passage["text"].lower() for token in tokens):
            hits.append(passage)
    return hits[:limit]


def assemble_context(condition: str, *, domain: str, query: str) -> dict[str, Any]:
    flags = condition_flags(condition)
    passages = retrieve(query) if flags["retrieval"] else []
    parts = [POLICY_SENTENCE]
    if flags["domain_prompt"]:
        parts.append(DOMAIN_PROMPTS[domain])
    if passages:
        parts.append("Retrieved notes:\n" + "\n".join(item["text"] for item in passages))
    text = "\n".join(parts)
    return {"condition": condition, "passages": passages, "text": text, **flags}


def filter_rulebook_hits(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop hits that contain study-corpus markers. Applied in every K condition."""
    kept = []
    for hit in hits:
        blob = " ".join(str(value) for value in hit.values())
        if any(marker in blob for marker in STUDY_MARKERS):
            continue
        kept.append(hit)
    return kept


def rulebook_leaks_study_fact(hits: list[dict[str, Any]]) -> list[str]:
    blob = " ".join(str(value) for hit in hits for value in hit.values())
    return [marker for marker in ("DEPO1", "Step ID 49", "VG11", "center-zone") if marker in blob]


_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def _nearest_number(answer: str, key: str) -> float | None:
    match = re.search(re.escape(key), answer)
    if not match:
        return None
    window = answer[match.end() : match.end() + 40]
    found = _NUMBER.search(window)
    return float(found.group()) if found else None


def judge_answer(answer: str, gold: dict[str, Any]) -> dict[str, Any]:
    """Accuracy requires every gold field. Faithfulness ignores omissions and rejects contradictions.

    ``gold["fields"]`` maps a key to a number or string.
    ``gold["must_not_claim"]`` lists phrases the answer must not contain.
    A tool payload from the same run is not an input.
    """
    fields: dict[str, Any] = dict(gold.get("fields") or {})
    banned = [str(item) for item in gold.get("must_not_claim") or []]
    present = {}
    mismatched = []
    for key, expected in fields.items():
        if str(key) not in answer:
            continue
        if isinstance(expected, (int, float)):
            got = _nearest_number(answer, str(key))
            present[key] = got
            if got is None or abs(got - float(expected)) > 1e-3:
                mismatched.append(key)
        else:
            present[key] = expected if str(expected) in answer[answer.index(str(key)) : answer.index(str(key)) + 80] else None
            if present[key] is None:
                mismatched.append(key)
    missing = [key for key in fields if key not in present]
    claimed_banned = [phrase for phrase in banned if phrase in answer]
    accurate = not missing and not mismatched and bool(fields)
    faithful = not mismatched and not claimed_banned
    return {
        "output_accurate": accurate,
        "faithful": faithful,
        "missing_fields": missing,
        "mismatched_fields": mismatched,
        "banned_claims": claimed_banned,
    }


def task_level_contrast(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    metric: str,
    *,
    n_boot: int = 2000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Difference of task means. Repetitions stay inside the task and are not the sample size."""

    def by_task(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
        grouped: dict[str, list[float]] = {}
        for row in rows:
            grouped.setdefault(str(row["task_id"]), []).append(float(row[metric]))
        return grouped

    left, right = by_task(rows_a), by_task(rows_b)
    tasks = sorted(set(left) & set(right))
    if not tasks:
        raise ValueError("no shared tasks")

    def task_mean(grouped: dict[str, list[float]], task: str) -> float:
        values = grouped[task]
        return sum(values) / len(values)

    observed = [task_mean(left, task) - task_mean(right, task) for task in tasks]
    point = sum(observed) / len(observed)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        draw = [rng.choice(tasks) for _ in tasks]
        boots.append(sum(task_mean(left, task) - task_mean(right, task) for task in draw) / len(draw))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    wins = sum(1 for value in observed if value > 0)
    losses = sum(1 for value in observed if value < 0)
    return {
        "n_tasks": len(tasks),
        "n_rows_a": len(rows_a),
        "n_rows_b": len(rows_b),
        "diff_task_mean": point,
        "ci95_task_bootstrap": [lo, hi],
        "tasks_a_higher": wins,
        "tasks_b_higher": losses,
        "tasks_tied": len(tasks) - wins - losses,
        "sample_unit": "task",
    }
