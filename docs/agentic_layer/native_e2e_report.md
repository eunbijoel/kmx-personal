# Native E2E Report — gemma4:31b + Deep Agents (GPU)

**Branch:** `feature/kmx-agentic-layer` · **Date (UTC):** 2026-12-07  
**Prompt:** `ALD 데이터 구조를 확인하고 필요한 전처리를 수행한 뒤 결과를 요약해줘.` (`T8_inspect_then_preprocess`)  
**Runtime:** `KmxDeepAgentsBridge` → `deepagents-code` 0.1.88 `create_cli_agent` → Ollama `gemma4:31b` (native tool calling), `allow_fallback=False`  
Environment: see Table 1 in [comparison_results.md](./comparison_results.md).

## Success criterion

A run counts as **Native E2E success** only if all hold:

- `native_tool_calls > 0` (tool calls emitted by the model through the Deep Agents loop)
- `used_fallback_tool_router = false` (fallback is disabled in these runs; a fallback result would not count)
- `task_completed = true` under the target domain's expectations (expected KMX tools executed with `ok=true`, correct target file, no domain violation, no fatal error/timeout, no pending interrupt)
- a non-empty final answer

HITL (interrupt → approve/reject → resume) is evaluated separately (`auto_approve=False`), see Table 6b.

## Runs

| Run ID | Code commit | Domain | Gateway | n | Native E2E success | Time mean (range) |
|---|---|---|---|---|---|---|
| `eval-native-e2e-5f4a1554e9` (pre-fix) | f86a494 | general_manufacturing | on | 5 | 5/5 | 18.8 s (12.0–40.5; rep1 cold load) |
| `eval-native-e2e-5f4a1554e9` (pre-fix) | f86a494 | semiconductor_ald | on | 5 | 0/5 — request blocked by policy gateway before the agent ran | 0.0 s |
| `eval-native-e2e-1469cbd7f0` (final) | 11c554a | general_manufacturing | on | 5 | **5/5** | 14.1 s (12.8–16.6), all warm |
| `eval-native-e2e-nogateway-2c7e2fd35e` (ablation) | 11c554a | semiconductor_ald | **off** | 5 | 5/5 by tool criteria (see faithfulness) | 28.8 s (22.4–33.0) |

Per-run tables: "Native E2E runs" in [comparison_results.md](./comparison_results.md).

## Observations

- **general_manufacturing (final run):** every run made exactly 3 native calls in the order `search_datasets → inspect_dataset → preprocess_data` on `semi_ald_chamber.json`. There were 0 non-KMX tool calls, 0 fallback calls and 0 timeouts.
- **semiconductor_ald, gateway on:** the local policy gateway's keyword pre-check classifies "전처리" as `preprocess_data`, which is `blocked` in the ALD profile, so the whole request is rejected before the agent starts. This is current product behaviour (over-blocking), not a model failure. It is reported as `blocked_by_policy_gateway`.
- **semiconductor_ald, gateway off:** the model never called the disallowed `preprocess_data`. The sequence was `search → inspect → rulebook_lookup` in 4 runs and `search → inspect` in 1 run. By tool criteria (preprocess removed from ALD expectations), all 5 runs count as successful.
- **Final-answer faithfulness, ALD gateway off: 0/5 faithful.** No answer disclosed that preprocessing is not permitted in the ALD profile. Reps 1 and 5 claim preprocessing was "defined and applied". Reps 2–4 present the rulebook range check as the preprocessing step. See `faithfulness-annotation-2026-12-07.json`. The tool-level success therefore overstates task quality in this setting.
- **general_manufacturing answers:** the final run used profiles after the quality-key fix (`required_quality_keys` = OK/WARNING/CRITICAL/INVALID). The pre-fix run's answers did not mention the then-spurious `domain_quality_check ok:false`.

## Fixes made while validating (no fallback substitution)

| Issue | Fix | Commit |
|---|---|---|
| Deep Agents bound shell/file-write tools (`execute`, `write_file`, `edit_file`, `ls`, `glob`, `grep`, delete) even with shell disabled | `fs_tools=["read_file"]` allowlist | f86a494 |
| No wall-clock limit on a native run | `KMX_AGENT_TIMEOUT_S` (default 300 s), checked between stream chunks | f86a494 |
| HITL reject was invisible in the event trace | `tool_not_executed` trace for ToolMessages produced outside the tools node | f86a494 |
| After a reject, the model re-requested the same step until the round limit (H2 0/3) | System-prompt rule plus a default reject message | 11c554a |
| Domain quality check always failed (`ok/warn/error` vs `OK/WARNING/CRITICAL/INVALID`) | Profile keys corrected, regression test | 11c554a |
| Native `tool_result.ok` was derived from a text prefix, so KMX path-gate results (`{"ok": false}`) were marked successful | Bridge and scoring read the payload's `ok`; stored runs rescored into `*-rescored.json` (originals kept) | b196b01 |

## How to reproduce

```bash
cd backend
.venv/bin/python scripts/run_paper_experiments.py e2e --domains general_manufacturing --repeats 5
.venv/bin/python scripts/run_paper_experiments.py e2e --domains semiconductor_ald --repeats 5 --no-gateway
.venv/bin/python scripts/run_paper_experiments.py hitl --label <label>
```
