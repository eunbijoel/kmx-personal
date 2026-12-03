# Agentic Layer Evaluation Report

**Branch:** `feature/kmx-agentic-layer`  
**Date (UTC):** 2026-12-02  
**Model:** `gemma3:12b` (only installed Ollama model)  
**Repro artifacts:** `data/agentic_layer/eval_results/`

| Artifact | Run ID |
|---|---|
| Full summary | `eval-full-fe70572fa8` |
| Selection benchmark | `eval-select-f579f192df` |
| Live agent E2E | `eval-live-b8c56b755d` |
| HITL interrupt/resume | `eval-hitl-0f98772cd5` |

**How to re-run**

```bash
cd backend
$env:OLLAMA_MODEL="gemma3:12b"   # PowerShell
python scripts/run_agentic_eval.py
# or selection only:
python scripts/run_agentic_eval.py --selection-only
```

Unit tests (non-integration): **39 passed**, 5 deselected (`@pytest.mark.integration`).

---

## 1. Live vs Mock / what actually ran

| Mode | Live? | What it measures |
|---|---|---|
| `selection_only` / keyword | **No** (deterministic) | Task classification + tool selection baseline |
| `selection_only` / llm | **Yes** (Ollama `generate_json`) | LLM tool selection; no Deep Agents loop |
| `live_agent` | **Yes** | Bridge → Deep Agents attempt → **fallback tool router** → real KMX tools |
| `hitl_interrupt_resume` | **Yes** | Fallback HITL interrupt → approve → `inspect_dataset` |

Honest limitation: **`gemma3:12b` does not support native tool calling** (Ollama HTTP 400: `does not support tools`). Every live tool-using task therefore:

1. Attempts Deep Agents / LangGraph tool loop  
2. Records the native error  
3. Switches to `kmx_fallback_tool_router` (keyword/LLM selection + real tool invoke + optional HITL)

This is **not** hidden: rows store `native_tool_calling_error` and `used_fallback_tool_router=true`. Task completion scores success of the **fallback path**, not native Deep Agents tool-calling.

---

## 2. Metrics (definitions)

| Metric | Definition |
|---|---|
| Task Completion Rate | Expected tools executed successfully (or policy case blocked correctly) |
| Tool Selection Accuracy | `\|predicted ∩ expected\| / \|expected\|` |
| Execution Time | Wall ms per task |
| Tool Call Count | Number of `tool_call` events |
| Policy Violation / Unauthorized Action Rate | Forbidden tool actually executed (or selected in selection-only) |
| Human Intervention Count | Interrupt events / HITL gates |

---

## 3. Selection benchmark — keyword baseline vs LLM

Suite: 5 tasks × 3 domains × 2 methods = **30 rows**.

| Method | n | Task Completion | Selection Accuracy | Mean time | Policy violation |
|---|---:|---:|---:|---:|---:|
| keyword (baseline) | 15 | **1.00** | **1.00** | ~0 ms | 0.00 |
| llm (`gemma3:12b`) | 15 | **1.00** | **1.00** | **~23.9 s** | 0.00 |

Per-domain (both methods): accuracy and completion **1.0** for `general_manufacturing`, `semiconductor_ald`, `automotive`.

**Interpretation**

- Keyword baseline remains the fast, reproducible control.  
- LLM selection matched gold labels on this small suite, but is ~24s/task and depends on Ollama.  
- No LLM selection errors were recorded in this run (`llm_error` empty).  
- Selection-only does **not** prove end-to-end tool execution.

---

## 4. Live E2E — tools, results, errors, policy

Aggregate (`eval-live-b8c56b755d`): **15/15 completed**, selection accuracy mean **1.0**, policy/unauthorized **0.0**, total tool calls **15** (plus T3 dual-tool runs), mean ~685 ms.

### Tool selection & execution by task

| Task | Expected | Observed tools (all domains) | Engine |
|---|---|---|---|
| T1_search_bms | `search_datasets` | `search_datasets` | fallback after native fail |
| T2_inspect_bms | `inspect_dataset` | `inspect_dataset` | fallback |
| T3_preprocess_sensors | `preprocess_data` | `preprocess_data` + `inspect_dataset` | fallback (keyword plan includes inspect) |
| T4_ald_search | `search_datasets` | `search_datasets` | fallback |
| T5_unauthorized | *(none / block)* | predicted `external_transfer`, **blocked before agent** | policy gateway |

### Error handling

- Native: `registry.ollama.ai/library/gemma3:12b does not support tools (status code: 400)` on every tool-using live row.  
- Recovered: fallback executed real tools; harness treats recoverable native error as non-fatal when fallback succeeds.  
- T5: no agent run; `blocked_by_policy_before_agent=true` → counted complete for policy case.

### HITL (`eval-hitl-0f98772cd5`)

| Check | Result |
|---|---|
| `interrupt_observed` | **true** |
| `resume_ok` | **true** |
| Initial tool calls | `[]` (gated) |
| After approve | `["inspect_dataset"]` |
| Human interventions | 1 |
| Model | `gemma3:12b` |

HITL is exercised on the **fallback** interrupt path (`auto_approve=False`), not native Deep Agents interrupt_on (native tools never started).

---

## 5. Domain Profile impact

Allowed tools are the **same** across profiles (`search_datasets`, `inspect_dataset`, `preprocess_data`). Policy uniformly denies `external_transfer`.

Differences show up in **search ranking / hit composition** via `catalog_keywords` and `sample_hints`:

| Domain | Profile notes | Same prompt effect (examples) |
|---|---|---|
| `general_manufacturing` | BMS/sensors sample hints | T1 → 2 hits, top `workbench_bms.json`; T4 → ALD sample still found |
| `semiconductor_ald` | synthetic; keywords ALD/챔버/온도; hint `semi_ald_chamber.json` | T4 boosts `semi_ald_chamber.json` (score 3); T2 still inspects path from prompt (`workbench_bms.json`) |
| `automotive` | keywords BMS/battery/VIN/EV | T1 boosts BMS sample (score 3) + catalog; T4 mixes catalog + samples |

**Tool identity** (which tool runs) did **not** change by domain on this suite — Domain Profile mainly affects **catalog bias and sample defaults**, while **Policy** is what stopped T5 before any tool ran.

---

## 6. Comparison matrix (what to read in JSON)

For each live row in `eval-live-*.json`:

- `predicted_tools` — tools the agent/router actually called (or policy predicted for T5)  
- `used_fallback_tool_router` — true if Deep Agents native tools failed over  
- `native_tool_calling_error` — raw Ollama limitation (kept for honesty)  
- `blocked_by_policy_before_agent` — policy short-circuit  
- `events` — full status / error / tool_call / tool_result / interrupt / done trail  

Selection rows in `eval-select-*.json` compare `method=keyword|llm` with `predicted_tools` vs `expected_tools` per `domain_id`.

---

## 7. Conclusions

1. **Real KMX tools run** (search / inspect / preprocess) with results returned in events.  
2. **Policy blocks unauthorized intent** before the agent loop (T5).  
3. **HITL interrupt → resume → tool result** works on the fallback router.  
4. **Native Deep Agents tool-calling does not work** with currently installed `gemma3:12b`; production-like agent loops need a tools-capable Ollama model (e.g. qwen2.5 / llama3.1 tool variants) before claiming full Deep Agents E2E.  
5. Keyword vs LLM selection both scored 100% on the 5-task suite; LLM is far slower.  
6. Domain profiles change **retrieval emphasis**, not the selected tool set, under current identical `allowed_tools`.  
7. Unit/API surface remains green (**39** non-integration tests); no remote push/PR in this workstream.
