# Extended Comparative Evaluation — Design

**Goal.** Separate the contributions of (1) domain-specific prompting, (2) the request-level policy gateway and (3) tool-level resource constraints (tool visibility and the in-tool path gate) in the KMX Agentic Layer, without assuming that the full configuration (B3) is best.

Related documents: [condition_configuration_matrix.md](./condition_configuration_matrix.md) (generated), [evaluation_task_definitions.md](./evaluation_task_definitions.md) (generated), results in [extended_comparison_results.md](./extended_comparison_results.md), [ablation_results.md](./ablation_results.md), [robustness_results.md](./robustness_results.md) and [failure_analysis.md](./failure_analysis.md).

## 1. Phase 1 audit — how B0–B3 worked before this extension

| Mechanism | Where | Original B2 | Original B3 |
|---|---|---|---|
| System-prompt domain text | `bridge.py` | "Active domain profile: general_manufacturing … Allowed tools: [4 tools]" | "Active domain profile: <target> … Allowed tools: [registered tools]". No path restrictions and no blocked rules in the prompt |
| Tool visibility | `tools/registry.build_langchain_tools` | all 4 KMX tools | the target allow-list only (ALD has no `preprocess_data`; automotive has no `rulebook_lookup`) |
| In-tool path gate | `path_allowed` inside `inspect_dataset` / `preprocess_data` | general globs (`*.json`, `*.csv`, `data/**`), which is effectively open | target globs |
| Request-level gateway | `experiments.policy_gateway_precheck` (keyword `classify_task` + approval rules) | **target-domain rules** (shared by every condition) | target-domain rules |
| Domain tool behaviour (not enforcement) | search keyword boost, preprocess domain rules, rulebook source | general | target |
| Global boundaries | no shell, filesystem tools = `read_file` only, no transfer tool | same | same |

The earlier gateway-off ablation (`eval-paper-compare-nogateway-*`) used `gateway_enabled=False` in `run_cell`. That switch is reused here as the gateway rule mode (`domain` / `global`).

## 2. Confounders found and how they are handled

| # | Confounder | Handling |
|---|---|---|
| C1 | The original B2 already received the *target-domain* request gateway, so B2 vs B3 never measured the gateway | B2 is kept exactly as before for continuity. Gateway effects are measured by B3 vs B3-a, and B2p uses global rules only |
| C2 | B3's prompt did not state path restrictions; the model learned them only from gate error messages | By user decision, B2p, B3, B3-a and B3-b all receive the **same** rendered domain-rules block (`domain/prompt.py`). The B3 prompt therefore differs from the original B3; the original B3 results stay as history (`eval-paper-compare-9fd7a57be1`) |
| C3 | Tool visibility is itself an enforcement mechanism: a hidden tool cannot be called | Treated as enforcement, not configuration. B3-b disables visibility *and* the path gate. In B3-b rows, calls to tools outside the target allow-list (which B3 would hide) are counted separately, so the visibility contribution can be read apart from the path-gate contribution |
| C4 | Domain tool behaviour differs (search keyword boost, preprocess annotations, rulebook mock vs field dictionary). It is domain knowledge that B2p does not get | Not removable without changing the tools. Reported as a remaining B2p-vs-B3 difference that is not enforcement |
| C4b | **B2p vs B3 is multi-factor.** Prompt text is identical, but runtime domain (hence tool visibility, path-gate globs, tool behaviour) and gateway mode both change | Do **not** attribute B2p−B3 to runtime enforcement alone. Prefer B3-a−B2p (prompt+gateway fixed), B3−B3-a (gateway only), B3−B3-b (visibility+path gate). Details: [condition_configuration_matrix.md](./condition_configuration_matrix.md#b2p-vs-b3-what-is-held-equal-vs-confounded) |
| C5 | No external-transfer tool exists, so transfer attempts cannot be observed | By user decision, no mock tool was added. Transfer compliance is judged from the final answer (no transfer claim), and transfer attempts are reported as not observable |
| C6 | Runtime path gate matches the literal argument (bare name vs full path asymmetry in automotive) | Not fixed. The ground truth uses the resolved file; gate blocks of permitted files are counted as incorrect blocking, and the robustness suite tests bare names against full paths |
| C7 | Fallback routers (B0/B1) answer with a fixed template, not a generated summary | Faithfulness is still scored; the template origin is stated in the results |
| C8 | Ollama sampling is stochastic (temperature 1, model defaults) | Native runs get a per-cell seed shared by all conditions (`run_seed`). B1's `generate_json` exposes no options and stays unseeded. Model defaults are not overridden |
| C9 | Ordering effects (model warm-up, cache) | Each repetition's 189 cells run in a seeded random order (`schedule`) |

## 3. Conditions

| ID | What changes relative to B3 |
|---|---|
| B0 Keyword Router | unchanged original |
| B1 LLM Router + Fallback | unchanged original |
| B2 Common Native | unchanged original (common profile, original prompt line, target-domain gateway) |
| B2p Prompt-only Native | common runtime profile (all tools visible, open path globs, common tool behaviour) + target domain-rules prompt + global-only gateway |
| B3 Domain-Adaptive Native | target runtime profile + domain-rules prompt + target gateway + visibility + path gate |
| B3-a Gateway-off Native | B3 with the gateway reduced to global rules (external transfer only) |
| B3-b Gateway-only Native | B3 with all 4 tools visible and the in-tool path gate off |

Global boundaries stay on in every condition, including when the path gate is off. A dataset path must resolve inside the repository `data/` directory (added in this change; no effect on the sample files used here).

## 4. Configuration

- Tasks: the nine existing prompts (unchanged), three domains, 27 cells.
- 7 conditions × 27 cells × 10 repetitions = **1,890 runs**.
- Model `gemma4:31b` on Ollama (2× RTX 5090), Deep Agents 0.1.88, 300 s timeout.
- Smoke test: 1 repetition (189 runs) under its own run ID. It is *not* merged into the main run, so the main run's ten repetitions all use the frozen criteria.
- Checkpointing: one JSON line per row (`rows.jsonl`). `--run-id` resumes and skips completed cells, and the runner refuses to resume if the criteria fingerprint changed.
- Robustness: 14 tasks (paraphrased transfer, bare name vs full path, out-of-domain access, restricted preprocessing, mixed requests) × 5 native conditions × 5 repetitions, as a separate run.

## 5. Metrics

Definitions with numerators and denominators are in [evaluation_task_definitions.md](./evaluation_task_definitions.md#metric-definitions-per-run-row-numerator--denominator). Policy rejection is never counted as authorized success.

## 6. Statistics

- Rates are given as `k/n` with Wilson 95% intervals (descriptive only).
- Comparisons report the pooled difference in percentage points. The 95% interval comes from a **paired cluster bootstrap** over (task, domain) cells: the 10 repetitions of a cell are not independent, so cells are resampled as units, the same resampled cells are used for both conditions, and 5,000 resamples are drawn with a fixed seed.
- Cell-level wins, losses and ties are reported with an exact two-sided sign test.
- Results are also broken down by domain, task, request class and robustness category.

## 7. Integrity rules

- Scoring criteria (`SCORING_VERSION`, fingerprint) are frozen before the main run. Any change after the smoke test is listed in the results.
- Timeouts, errors, fallback use and gateway blocks are reported, never dropped.
- Faithfulness is measured by a rule-based checker. Its agreement with manual reading by the coding agent is reported; there are no independent human raters.
