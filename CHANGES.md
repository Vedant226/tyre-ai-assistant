# Changes — Tyre AI Assistant fixes

All changes are confined to the **live request path**. No architecture was
redesigned, no functionality removed, no dead code touched.

## Files modified
1. `app.py`
2. `rag_engine.py`
3. `rule_engine.py`

(`AUDIT_REPORT.md` and this file added.)

---

## 1. AI timeout / cold start  (`app.py`)

**Root cause:** no `keep_alive` (model unloaded after 5 min idle → recurring cold
starts), no warm-up (first query always cold), 30 s hard timeout, no retry. A
cold `gemma3:4b` measured 16 s; under load + large prompt it can exceed 30 s.
The timed-out daemon thread kept loading the model, which is why a *manual*
re-ask succeeded.

**Fix:**
- Added `OLLAMA_KEEP_ALIVE = "30m"` and pass `keep_alive` on every `ollama.chat`
  call (real calls + warm-up) so the model stays resident.
- Raised the per-attempt timeout to 45 s and added an **automatic retry**
  (`OLLAMA_MAX_RETRIES = 2`): split the call into `_ollama_call_once()` returning
  `(text, status)`, with `ollama_chat_with_timeout()` retrying on timeout/error.
  The first (warming) attempt makes the retry fast.
- Added `warm_up_model()` — a one-shot background daemon thread fired at startup
  that loads the model while the user reads the welcome message.

## 2. Recommendation / replacement routing  (`app.py`, `detect_query_intent`)

**Root cause:** (a) recommendation patterns had no `recommend/suggest` keyword, so
`"recommend replacement for tyre 205"` fell through to a plain tyre lookup;
(b) the predictive pattern was checked before replacement-ranking and shadowed
`"which tyre should I replace first?"`.

**Fix:**
- Added an explicit recommendation-verb branch (`recommend|suggest|advise|advice`):
  with a tyre ID → `merged_knowledge` (advice grounded in that tyre's data);
  otherwise → `recommendation`.
- Moved the replacement-ranking block **before** predictive. Legitimate predictive
  queries (`"which tyres will fail next month?"`) are unaffected — verified.

## 3. Conversation memory — contextual compare  (`app.py`, `detect_query_intent`)

**Root cause:** the compare pattern required two numeric IDs, so
`"compare it with tyre 205"` matched the tyre-lookup pattern instead and silently
switched the active tyre to 205.

**Fix:** added a contextual-compare branch that, when an active tyre is set,
resolves `"compare it with N"` to `compare(active_tyre, N)`.

## 4. Database grounding  (`app.py`)

**Root cause:** the deterministic report table is code-computed (correct), but the
appended LLM prose could relabel the verified status (`gemma3:4b` drift).

**Fix:** hardened the prompts in `generate_ai_tyre_analysis`, `handle_follow_up`,
and `handle_tyre_comparison` to state the verified Status/Risk words explicitly
and forbid changing/upgrading/downgrading them.

## 5. Rule-engine band defect — *no tyre was ever "Healthy"*  (`rule_engine.py`)

**Root cause (found during testing):** thresholds overlap (`>=15` Healthy and
`>=8` Moderate both match NSD 16). The old "highest-severity-wins" tiebreak picked
Moderate Wear for every value ≥ 15, so **all** NSD ≥ 8 tyres were reported
"Moderate Wear" — a healthy tyre at NSD 20 showed as Moderate. This corrupted the
source of truth feeding reports, analytics, comparisons, and grounded prompts.

**Fix:** select the matched band whose threshold is **closest to the value**
(tightest bound). Verified across 11 NSD values:
`20.2/16.3/15 → Healthy`, `12/8 → Moderate Wear`, `7/4/3.5 → High Risk`,
`3/1/0 → Critical`.

## 6. RAG performance  (`rag_engine.py`)

**Root cause:** `search_knowledge` re-instantiated `HuggingFaceEmbeddings` and
re-opened Chroma on every call (first call ≈41.7 s; repeated load overhead after).

**Fix:** `@lru_cache` on `get_embeddings()`; new cached `get_vector_db()` reused by
`search_knowledge`. Also added an empty-result guard so an empty corpus can't crash
BM25.

---

## Before vs. after

| Scenario | Before | After |
|----------|--------|-------|
| First query (cold) | 16 s, often timed out at 30 s; manual retry needed | warm-up + 45 s + auto-retry; succeeds (~20 s incl. DB connect) |
| Warm query | 2.5 s | 2.5 s (model kept resident, no recurring cold starts) |
| RAG first call | ≈41.7 s every time it reloaded | ≈model-load once per process, then cached |
| "Recommend replacement for tyre 205" | tyre_lookup (health dump) | merged_knowledge (grounded advice) |
| "Which tyre should I replace first?" | predictive forecast | replacement_rank |
| "Compare it with tyre 205" | switched active tyre, dropped "it" | compare(active, 205) |
| Healthy tyre (NSD 16) status | "Moderate Wear" (wrong) | "Healthy" (correct) |

## Test results
- Intent routing: **21/21** representative queries route as expected (incl. all
  previously-broken cases; no regressions).
- Rule-engine bands: **11/11** NSD values classify correctly.
- End-to-end (live DB + Ollama + RAG): greeting, tyre lookup (203 Critical,
  205 Healthy), knowledge, merged recommendation, follow-up memory, analytics,
  count, and comparison all produce correct, grounded output.

## Known remaining limitations
- For a tyre with zero measured wear (`avg_nsd == standard_nsd`), `wear_rate = 0`
  so "Est. Remaining" shows `~0 km` (pre-existing display quirk; should read
  "N/A"). Low severity, not addressed to avoid scope creep.
- The dead second/third architectures (`handlers/*`, root `ai_client.py`/
  `prompts.py`/`intent_router.py`/`tyre_parser.py`, `config.py`, `cache_utils.py`,
  `ai/{ai_client,response_formatter,knowledge_router}.py`) remain in the tree,
  unused. Recommend removing or wiring them in a follow-up — left intact per the
  "don't remove functionality / preserve backward compatibility" rule.
- `gemma3:4b` can still occasionally drift on phrasing; grounding is enforced by
  prompt, not hard post-validation. A deterministic post-check that strips/repairs
  any contradicting status word is a possible future hardening.
