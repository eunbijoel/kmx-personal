# Agentic Layer — Phase 0 Baseline

**Date:** 2026-12-02  
**Branch:** `feature/kmx-agentic-layer`  
**Base HEAD:** `42a946ee2912d561953e5a20fb14b579160923f8`  
**Main codebase:** `kmx-personal` (local `C:\Users\keti\OneDrive\문서\GitHub\kmx`)

## Baseline test run

```
pytest tests/ -m "not integration"
→ 31 passed, 2 deselected (2026-12-02)
```

## Status legend

| Tag | Meaning |
|---|---|
| REAL | Executable end-to-end in this checkout |
| PARTIAL | Works with gaps |
| MOCK | Fixture / simulated |
| ORPHAN | Present but not on a live path |
| MISSING | Not implemented |

---

## 1. kmx-personal (primary)

| Capability | Status | Notes / paths |
|---|---|---|
| Manufacturing preprocess | **REAL** | `backend/manufacturing/preprocess.py`, API `/ui/api/manufacturing/preprocess` |
| AAS draft / validate / register | **REAL** (subset) | Structural AAS v3 JSON; not IDTA-certified. `aas_builder.py`, `pipeline.py` |
| Agent Workbench fixed pipeline | **REAL** | Upload→retrieve→map→validate→Evidence→HITL. **Not** a free agent. `manufacturing_agent/workflow.py` |
| HITL approve/modify/reject | **REAL** | `hitl.py`; export blocked until APPROVED |
| Evidence bundle + hash reapproval | **REAL** | `schemas.py` EvidenceBundle; `check-source-hash` |
| Workbench DID/VC RBAC | **REAL** (local) | `auth.py`; placeholder crypto — not enterprise IdP |
| Rulebook field_dictionary | **REAL** | Platform vocab, **not KSA-certified** |
| Rulebook mock JSON | **MOCK** | Test fixture |
| Ollama mapping refine | **PARTIAL** | Works when model installed; safe fallback |
| Catalog / search UI APIs | **PARTIAL** | File-backed `catalog.json`, ILIKE semantic search |
| EDC / K-EDC negotiation | **MOCK** | In-process connector stubs; `future_kedc_adapter` flag only |
| ODRL evaluate | **PARTIAL** | Simple allow/deny; not used by Workbench |
| Deep Agents / LangGraph | **MISSING** | Fixed pipeline only |
| Vector RAG / Chroma | **MISSING** | Documented historically, not in this checkout |

**Reuse for Agentic Layer:** Evidence/HITL patterns, rulebook adapter interface, Ollama client, preprocess/AAS/catalog APIs as Tools.  
**Do not replace:** Existing Workbench UI/API — keep and extend alongside new agent runtime.

---

## 2. coding_agent (reference)

| Capability | Status | Notes |
|---|---|---|
| deepagents-code runtime | **REAL** | `create_cli_agent` → LangGraph graph |
| DeepAgentsBridge | **REAL** | `coding_agent/bridge.py` — run/stream/resume |
| Event vocabulary | **REAL** | `coding_agent/events.py` |
| SqliteSaver checkpoints | **REAL** | LangGraph checkpointer |
| Mid-tool HITL interrupt | **REAL** | Approve/Reject via `Command(resume=...)` |
| Ollama-first LLM | **REAL** | `ollama:<tag>` model strings |
| Streamlit workbench UI | **ORPHAN** (for KMX) | Not reusable in FastAPI |
| Excel Analyzer tools | **PARTIAL** | External analyzer dependency |
| Shell / file coding tools | **REAL** but **disable for KMX** | `enable_shell=False` |

**Reuse:** Bridge pattern, events, checkpoint/HITL resume, `create_cli_agent` with KMX tools only.  
**Leave behind:** Streamlit, Excel, coding workspace shell.

Smoke check (this environment): `create_cli_agent('ollama:gemma3:12b', ...)` → `CompiledStateGraph` OK after installing `deepagents-code[ollama]==0.1.88`.

---

## 3. kmx (eunbijoel/kmx) / upstream patterns

Same family as kmx-personal origins. Identity/contract/connector mocks and semantic search patterns already mirrored in personal. No separate Deep Agents runtime.

---

## 4. eunbi-catena (local)

Path: `C:\Users\keti\OneDrive\문서\GitHub\eunbi-catena`

| Area | Status | Notes |
|---|---|---|
| Catena-X demo apps / hub | **PARTIAL** | Separate PoC tree (`catena-x`, `kmx-enterprise-journey`) |
| Data-space verify fixtures | **PARTIAL** | Scenario/adapter scripts |
| Direct import into kmx-personal | **MISSING** | Not packaged as library; reuse ideas / sample data only |

---

## 5. What to build vs reuse

| Build | Reuse |
|---|---|
| Deep Agents runtime wired into FastAPI | coding_agent Bridge/events pattern + deepagents-code |
| KMX Tools: search / inspect / preprocess | Existing catalog, analyze, preprocess APIs |
| Domain Profiles | Rulebook adapter factory pattern |
| Tool Registry + orchestration | New (Phase 2–4) |
| Policy gateway (local) | Separate from MOCK EDC; reuse Workbench HITL/Evidence where possible |
| Agentic UI page | Jinja shell like Workbench |

---

## 6. Constraints recorded

- Official KSA rulebook content: **MISSING** — use adapters only, never claim certification.
- Real K-EDC: **MOCK** — do not mark as integrated.
- No remote push/PR on this feature branch per task instructions.
- Existing Workbench remains intact.
