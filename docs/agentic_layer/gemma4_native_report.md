# gemma4:31b Native Tool Calling Follow-up

**Branch:** `feature/kmx-agentic-layer`  
**Artifact:** `data/agentic_layer/eval_results/eval-native-gemma4-31b.json`

## What we did

1. User-approved download: `ollama pull gemma4:31b` → **success** (~20 GB)
2. Domain profiles + default `OLLAMA_MODEL` preference updated to prefer `gemma4:31b` (fallback `gemma3:12b`)
3. Live `/api/chat` tools probe
4. Deep Agents native attempt (`allow_fallback=false`)

## Results

| Check | Result |
|---|---|
| Installed | Yes (`gemma4:31b`) |
| Tag capabilities | `completion`, `vision`, `tools`, `thinking` |
| Live tools probe (`ping`) | **PASS** — returned `tool_calls` in ~424s |
| Live KMX `inspect_dataset` schema probe | **TIMEOUT** (15m, CPU) — inconclusive, not a tools-capability denial |
| Deep Agents native E2E | **Not completed** on this host (CPU-only, 100% CPU; aborted after long hang) |
| Fallback credited as native? | **No** |

### Host constraint

`nvidia-smi` unavailable. Ollama ran `gemma4:31b` on **100% CPU**. That makes full agent loops impractical in-session even though tool calling itself works.

## Interpretation

- **Model choice is correct for Native Tool Calling** (unlike `gemma3:12b`).
- **Ollama-native tool calling: verified.**
- **Deep Agents native tool loop: not yet proven end-to-end here** due to CPU latency, not due to `does not support tools`.

## Recommended next step

Re-run Native / Domain-Adaptive compare on a **GPU** host (or try smaller `gemma4:12b` / `gemma4:e4b` if you want faster local iteration):

```powershell
$env:OLLAMA_MODEL="gemma4:31b"
python backend/scripts/run_agentic_eval.py --compare-only
```
