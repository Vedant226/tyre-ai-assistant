# Tyre AI Assistant — Response Quality & Intelligence Pass

_Date: 2026-06-24. Pipeline/architecture unchanged. Only response quality, grounding,
routing precision, conversational intelligence, and language support improved._

> Note on where responses come from: the live responses are generated in the `app.py`
> handlers + `SYSTEM_IDENTITY` + the Ollama call. The `ai/response_formatter.py` /
> `ai/ai_client.py` modules are **not in the live path** (documented in `AUDIT_REPORT.md`).
> All quality changes were therefore made at the actual generation points, preserving the
> execution flow (intent → handler → Ollama → UI) and every API/handler signature.

## Files modified
- `app.py` — all changes below except where noted.

## Issue-by-issue (root cause → change → before/after)

### 1. Multi-intent understanding
- **Root cause:** `detect_query_intent` returned on the first `^hello` match, discarding the
  rest of the query.
- **Change:** a multi-intent strip at the top of `detect_query_intent` removes a leading
  greeting, re-detects the remainder, and (if substantive) routes there with a
  `greeting_prefix` flag; the main engine prepends a localized "Hello 👋".
- **Before:** `Hello how is my tyre 203` → greeting only.
  **After:** → `tyre_lookup(203)` with greeting prefix. (`Hi, compare tyre 203 and 210` →
  `compare` + prefix.)

### 2. Grounding — never alter DB values
- **Root cause:** `SYSTEM_IDENTITY` didn't lock numeric facts; LLM could restate NSD 1.0 as
  "zero".
- **Change:** added an IMMUTABLE FACTS block to `SYSTEM_IDENTITY` (NSD/PSI/Status/Risk/Wear/
  Remaining/IDs are facts to explain, quoted exactly, never recomputed/relabelled).
- **Before:** "Zero NSD" for a 1.0 mm tyre. **After:** prose consistently says "1.0 mm /
  Critical"; verified twice on tyre 203 — prose never says zero.

### 3. No hallucinated numbers/terms
- **Root cause:** no anti-invention rule; wrong NSD expansion.
- **Change:** `SYSTEM_IDENTITY` now forbids fabricated %/stats/benchmarks, fixes
  `NSD = Non-Skid Depth` (never "Normalized Sidewall Depth"), and instructs "I don't have
  verified data" instead of estimating.

### 4. Database awareness
- **Root cause:** "what is in your database?" hit the knowledge handler → generic answer.
- **Change:** new `db_info` intent (checked before greeting/knowledge) + `handle_db_info()`
  returning a grounded, app-specific description (tyre records, NSD, PSI, vehicle mapping,
  status/risk, analytics, replacement history, RAG/glossary). No LLM → no hallucination.

### 5. Analytics: displayed vs whole fleet
- **Root cause:** `generate_fleet_analytics_ai` scored only the displayed subset yet labelled
  it "Fleet Health: 0/100".
- **Change:** relabelled to "Displayed Tyres Score (this view only)"; the header now shows the
  true fleet size via `get_fleet_total()` ("showing 10 of 84,804 in fleet"); the prompt is
  instructed not to generalize the fleet from the subset.
- **Before:** "Fleet Health 0/100" from 10 rows. **After:** "showing 10 of 84,804 in fleet" +
  "Displayed Tyres Score".

### 6. Prediction quality
- **Root cause:** `handle_predictive_maintenance` treated already-critical tyres (NSD ≤ 3) as
  future predictions ("0 months").
- **Change:** split output — "🔴 Already Critical — Immediate Replacement Required (N)"
  (current status) vs a genuine forecast for tyres with remaining life and measurable wear.
- **After:** verified — 50 NSD≤3 tyres now appear under "Already Critical", not the forecast.

### 7. Engineering tone
- **Change:** added a VOICE section to `SYSTEM_IDENTITY` banning filler ("Let's break it
  down", "Let's dive deep", "I'm an AI language model", "I'm functioning optimally",
  "fascinating", …). Effective on the SYSTEM_IDENTITY-driven paths (lookup, analysis,
  follow-up, comparison, recommendation, general); see limitations for the knowledge path.

### 8. Hindi / Hinglish
- **Root cause:** no language handling.
- **Change:** `detect_language()` (Devanagari → Hindi; romanized-Hindi markers → Hinglish) is
  set per turn; `language_instruction()` is injected into the system prompt (via
  `build_conversation_context`) **and** a forceful, example-anchored directive is prepended to
  the user turn in `ai_respond`. The AI cache key now includes language.
- **After:** Hindi replies fully in Hindi across handlers; Hinglish works on
  general/lookup/recommendation/follow-up. (Knowledge path: see limitations.)

### 9. Follow-up context
- **Root cause:** bare "why?" / "how is it?" weren't follow-up patterns.
- **Change:** added contextual follow-up patterns, gated to fire only when no explicit tyre
  ID is present (so "how is my tyre 203" still routes to lookup). Active-tyre tracking
  (fixed earlier) is retained.
- **After:** full chain verified — `Show 203 → How is it? → Should I replace it? → Why? →
  Compare it with 205` keeps tyre 203 active throughout and stays grounded.

### 10. Response formatting
- **Change:** `SYSTEM_IDENTITY` now requires concise, non-repetitive, sectioned output. The
  existing per-handler section templates (Summary / Status / Action / Confidence) are
  preserved. (The dead `ai/response_formatter.py` was intentionally not wired — that would be
  a redesign.)

## Test results
- Intent routing + multi-intent + db_info + follow-ups: **22/22**.
- Language detection: **6/6** (Hindi/Hinglish/English).
- Live end-to-end: db_info (grounded), predictive split (50 already-critical surfaced),
  analytics relabel (true fleet total), grounding (NSD 1.0 never "zero", ×2),
  Hindi/Hinglish generation, and a 5-turn conversation chain with intact memory — all pass.
- Regression: tyre lookup (205 Healthy, 203 Critical), analytics, count, comparison — no
  regressions.

## Performance impact
- Negligible. `db_info` is canned (no LLM). Analytics adds one `get_fleet_total()` COUNT
  query (cheap, server-side). Language directives add a few tokens. Warm responses remain
  ~2–8 s.

## Known limitations
- **Knowledge-concept path + Hinglish/banned-phrases:** that path builds its prompt via the
  frozen `ai/` pipeline (`build_prompt`), whose English/structured template dominates
  `gemma3:4b`; it tends to stay English-leaning and occasionally leaks a filler opener.
  Fixing it cleanly means rewriting the knowledge prompt (a pipeline change), so it was left
  as-is. Hindi still works there; other paths handle Hinglish well.
- Grounding is enforced by prompt, not hard post-validation; a small model can still drift
  rarely. A deterministic status/number post-check is a future hardening.
- Pre-existing (out of scope): the count handler caps its scan at 9,999 rows, so its "fleet
  total" undercounts vs. the true 84,804 now shown by analytics — worth reconciling later.
