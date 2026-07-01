# Tyre AI Assistant — Audit Report & Fixes

_Date: 2026-06-24_

## Phase 1 — Project Audit

### Real architecture (as wired, not as described)

`streamlit run app.py` is the only entrypoint. `app.py` (2,221 lines) is a **self-contained monolith**: it does its own intent detection (`detect_query_intent`), its own Ollama calls (`ollama_chat_with_timeout`), and contains every handler inline.

The live request path is:

```
Streamlit input
  → detect_query_intent()            (app.py:386)        regex intent router
  → glossary router / handler switch (app.py:1959-2154)
  → handle_*()                       (app.py)            per-intent handlers
      ├─ database.get_tyre_data/get_tyres   (remote AWS RDS MySQL)
      ├─ rule_engine.apply_business_rules   (NSD → status/risk/action)
      ├─ rag_engine.search_knowledge        (Chroma + MiniLM + BM25)
      ├─ tyre_glossary.TYRE_GLOSSARY        (static dict)
      └─ ai.build_context / determine_reasoning / build_prompt   (knowledge intent only)
  → ai_respond() → ollama_chat_with_timeout() → Ollama (gemma3:4b)
  → markdown back to Streamlit
```

### Dependency graph (live vs. dead)

**LIVE** (imported, directly or transitively, by `app.py`):
`app.py`, `database.py`, `rule_engine.py`, `business_rules.py`, `rag_engine.py`,
`tyre_glossary.py`, `ai/context_builder.py`, `ai/reasoning_engine.py`,
`ai/prompt_builder.py`, `ai/query_understanding.py`, `ai/intent_detection.py`,
`ai/context_router.py`.

**DEAD / UNREFERENCED** (no path from `app.py`; a self-contained second architecture):
`handlers/*` (all 7 files), `intent_router.py`, `tyre_parser.py`,
root `ai_client.py`, root `prompts.py`, `config.py`*, `cache_utils.py`,
`ai/ai_client.py`, `ai/response_formatter.py`, `ai/knowledge_router.py`.

\* `config.py` is **not imported by `app.py`** — `app.py` re-declares its own constants
(`OLLAMA_MODEL`, `MAX_CONTEXT_TURNS`, timeouts) at lines 61-67. The two even disagree:
`config.MAX_CONTEXT_TURNS = 8` vs `app.MAX_CONTEXT_TURNS = 4`.

### Duplication / dead code / shims found
- **Triple architecture**: the monolith (live), the `ai/` clean pipeline (partly live, only
  3 functions reached via a backward-compat shim `ai/context_builder.build_context`),
  and the `handlers/` + root-`ai_client`/`prompts` pipeline (fully dead).
- `ai/context_builder.build_context` (line 414) is explicitly labelled "Legacy function
  maintained for backward compatibility" — a shim that rebuilds the full pipeline objects.
- `SYSTEM_IDENTITY` exists twice (app.py:188 live; prompts.py dead).
- `TTLCache` exists twice (app.py:73 live; cache_utils.py dead).
- Constants duplicated between `app.py` (live) and `config.py` (dead).

### Session-state flow
`st.session_state`: `messages`, `current_tyre_id`, `current_tyre_data`,
`current_topic`, `last_intent`, `analytics_page`. Set by `handle_tyre_query`
(app.py:847-849) and `handle_merged_knowledge`; read by follow-up/recommendation
handlers and the sidebar. Conversation memory for the LLM = last `MAX_CONTEXT_TURNS*2`
messages truncated to 1200 chars (`build_conversation_context`, app.py:265).

## Phase 2 — Run / environment verification

| Component | Result |
|-----------|--------|
| Python | 3.13.5, `venv/` present with Streamlit |
| Ollama | v0.30.10 running; `gemma3:4b` present (also qwen2.5, llama3.2) |
| Database | ✅ AWS RDS reachable; `get_tyre_data("203")` returns a row. **First connect ≈9.3 s** (remote RDS cold). |
| RAG / Chroma | ✅ `search_knowledge` returns context. **First call ≈41.7 s** (embedding model load). |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| All live modules | compile cleanly (`py_compile`) |

## Phase 4/5 — Confirmed failures & root causes

### #1 AI Timeout (HIGH) — confirmed
Measured: cold `gemma3:4b` = **16.3 s**, warm = **2.5 s**.
- **Root cause A**: no `keep_alive` → Ollama unloads the model after its default 5 min idle,
  so the next query is a cold start every time. (app.py:151-158)
- **Root cause B**: no warm-up at startup → the very first user query is always cold.
- **Root cause C**: cold start + large prompt (full `SYSTEM_IDENTITY` + up to 8 history
  messages × 1200 chars + RAG/glossary context) under CPU contention can exceed the 30 s
  hard timeout (app.py:167).
- **Root cause D**: no retry. The daemon thread that "times out" keeps loading the model in
  the background, which is exactly why *manually* repeating the query succeeds — the retry
  was being done by the human. (app.py:165-174)

### #2 Recommendation routing (HIGH) — confirmed
Empirical (`detect_query_intent` order):
- `"Recommend replacement for tyre 205"` → **tyre_lookup** (wrong). The recommendation
  patterns (app.py:542-550) have **no `recommend`/`suggest` keyword**, so the query falls
  through to the tyre-ID pattern (app.py:556).
- `"Which tyre should I replace first?"` → **predictive** (wrong; should be
  replacement_rank). The predictive pattern `(?:which|what)\s+tyre.*(?:...|replace|...)`
  (app.py:410) is checked **before** replacement_rank (app.py:422) and shadows it.

### #3 Database grounding (MEDIUM) — confirmed by design
The deterministic report table is computed in code from `apply_business_rules`
(well-grounded). But the appended LLM prose (`generate_ai_tyre_analysis`, app.py:770) can
still restate a different status word. Instructions say "do NOT override" but don't forbid
re-labelling, and `gemma3:4b` drifts.

### #4 Conversation memory (MEDIUM) — confirmed
`"compare it with tyre 205"` → **tyre_lookup** for 205 (switches active tyre, drops "it").
The compare pattern (app.py:396) requires **two** numeric IDs, so contextual single-ID
compares are unsupported and silently re-point the active tyre.

### #8 Rule-engine band defect (HIGH) — found during testing
`rule_engine.apply_business_rules` used a "highest-severity-wins" tiebreak over
overlapping thresholds (`>=15` Healthy, `>=8` Moderate). For any NSD ≥ 15 both
match and Moderate (priority 2) beat Healthy (priority 1) → **no tyre was ever
reported "Healthy"**; a near-new tyre at NSD 20.2 showed "Moderate Wear". This
corrupts the verified status that reports/analytics/comparisons/grounding rely on.
(rule_engine.py:84-125)

### #7 Performance (HIGH) — confirmed
`rag_engine.search_knowledge` **re-instantiates `HuggingFaceEmbeddings` and re-opens Chroma
on every call** (rag_engine.py:176-185). First call ≈41.7 s; every subsequent recommendation/
merged query pays repeated model-load overhead. Slowest stage by far.

## Phase 6/7 — Fixes implemented (live path only; architecture preserved)

See `CHANGES.md` for exact diffs. Summary:
1. **Timeout** — `keep_alive` on every Ollama call, background warm-up at startup, automatic
   single retry on timeout/error.
2. **Routing** — added `recommend/suggest/advise` patterns (incl. tyre-specific →
   merged_knowledge); moved replacement-ranking ahead of predictive.
3. **Grounding** — hardened analysis/follow-up/compare prompts to forbid changing the
   verified status word.
4. **Memory** — contextual compare (`compare it with N`) resolves the active tyre.
5. **Performance** — cached embeddings + Chroma client (module singletons).
