# Enterprise Access Layer — User Management, Subscriptions, Session Memory

_Date: 2026-06-24. The existing AI pipeline (`ai/*`, all handlers, `database.py`) is
**unchanged and functionally identical**. A new layer was added BEFORE it._

## New execution flow

```
User
 → Authentication            (access/auth.py)
 → [per message] cheap regex intent detection   (existing detect_query_intent)
 → ACCESS GATE               (access/gate.py)
        1. Permission   (role ∩ plan)            (access/permissions.py)
        2. Rate limit   (subscription quota)     (access/rate_limiter.py)
 → Existing AI pipeline (only if allowed)        (handlers + ai/* — UNCHANGED)
 → Session Memory record     (access/session_memory.py)
 → Streamlit UI
```

The pipeline receives a `UserContext` via Streamlit session state — no pipeline code
changed. Permission + quota are checked on the **cheap** regex intent, so a denied request
never touches the DB, RAG, or the LLM.

## Architecture

| Concern | Module | Notes |
|---------|--------|-------|
| Config loading | `access/config_loader.py` | Caches `config/*.json`; `reload()` for hot edits |
| Permissions | `access/permissions.py` | **Single** engine. `effective = role.capabilities ∩ plan.features` |
| Subscriptions | `access/subscriptions.py` | Daily limits, feature flags, quota label |
| Rate limiting | `access/rate_limiter.py` | Per-user usage; daily roll-over; pluggable `_STORE` (→ Redis/DB) |
| Session memory | `access/session_memory.py` | Structured state + turn log + compression + isolation |
| Authentication | `access/auth.py` | Guest + `users.json`; emits a `UserContext` |
| UserContext | `access/user_context.py` | Combines identity + subscription + permissions + session |
| Gate | `access/gate.py` | Orders permission → rate-limit; returns `GateDecision` + friendly message |

### Config-driven (no code change to extend)
- `config/roles.json` — 9 roles → capabilities + scope. `administrator` = `["*"]`.
- `config/plans.json` — Free Guest / Member / Professional / Enterprise → daily limit
  (`-1` = unlimited) + unlocked features (`["*"]` = all).
- `config/permissions.json` — intent → required capability, public capabilities,
  rate-limited intents.
- `config/users.json` — demo directory (plaintext demo passwords; replace with hashed/SSO).

### Role vs. Subscription (kept independent)
- **Role** decides *which modules* a user may use.
- **Plan** decides *which of those are unlocked* + the daily message quota.
- Effective access = intersection. Example: a Fleet Manager (role allows analytics) on the
  Free plan is **denied analytics with a subscription/upgrade message**; on Enterprise,
  everything is unlocked.

## Files
**New:** `access/{__init__,config_loader,permissions,subscriptions,rate_limiter,session_memory,auth,user_context,gate}.py`,
`config/{roles,plans,permissions,users}.json`.
**Modified (`app.py` only — entry/orchestration, never handlers/pipeline):**
- imports of the access layer;
- default Guest `UserContext` in session-state init;
- a sidebar **Account** panel (login / logout / quota bar);
- the **gate** check after intent detection and before the glossary/dispatch — denial returns
  a friendly message and skips all processing;
- post-pipeline quota consumption + session-memory recording;
- Quick-Action buttons disabled by capability (so they can't bypass the gate).

## Session memory
- Structured: active tyre/vehicle/fleet, current topic/intent, last report/analytics/
  comparison/recommendation, recent DB results / AI responses / questions, full turn log.
- Each turn: query, response, timestamp, intent, entities, tyre/vehicle IDs, confidence.
- **Compression:** keeps the last 20 turns verbatim; folds older turns (>50) into a compact
  summary (topics + tyres discussed) — so prompts never carry the whole history.
- **Isolation & lifecycle:** one `SessionMemory` per session id, created at login, cleared on
  logout. Verified two users never share state.
- Reference resolution ("it", "compare it", "why", "how is it") was already implemented in
  `detect_query_intent` via the active-tyre tracking and is preserved.

## Test results
- **Access unit tests: 33/33** — per-role/plan/intent permission matrix, subscription gating
  (role allows but plan blocks → "subscription"), rate limiter (guest 10/day, 11th blocked,
  next-day reset, enterprise unlimited), session tracking + isolation + compression.
- **Integration tests (through the engine gate): 12/12** — guest blocked from fleet data
  (no handler runs) with friendly message; fleet manager full access; member partial;
  quota exhaustion; session isolation.
- **Regression: routing 22/22**, live pipeline produces the identical grounded report for an
  authorized user, quota records correctly.
- **Headless `streamlit run app.py`: clean boot, no errors.**

## Performance
- Gate runs on the cheap regex intent only; permission/subscription/role configs are
  `lru_cache`d. The sole added DB call is `get_fleet_total()` in analytics (from the prior
  pass), not in the gate. Denied requests are now *cheaper* (skip DB/RAG/LLM entirely).
- No measurable latency added to allowed requests.

## Security validation
- Permission + quota enforced **before** DB/RAG/predictions/reports/prompt generation.
- Guests/unauthorized roles cannot trigger expensive processing via chat **or** Quick Actions
  (buttons disabled by capability).
- Confidential fleet data (lookups, analytics, predictions) is gated by role∩plan.
- Sessions are isolated; logout clears memory.

## Update — anonymous abuse & persistent quota (2026-06-24)

Two follow-ups resolved:

1. **Guest quota independence + anti-reset.** Guests now get a **stable** id: a
   hashed client IP (`access/identity.py`) when available — so opening a new tab
   or session from the same client keeps the same quota bucket — falling back to
   a per-session UUID when the IP can't be read. Fixes both the shared-`"guest"`
   bucket bug and trivial quota reset via new sessions.
2. **Persistent, pluggable store.** Usage now lives in SQLite (`access/storage.py`,
   `data/usage.db`) via `rate_limiter.ensure_persistent()`, so **quota survives
   app restarts** and is shared across processes. The library still defaults to an
   in-memory backend (tests stay hermetic); the app opts into SQLite at startup.
   `set_backend()` allows swapping to Redis/DB later.

Verified: 9/9 persistence+identity checks (survives a simulated restart; daily
counter resets while lifetime/tokens persist; same IP → same id regardless of
session; graceful UUID fallback when no IP).

Residual caveat: IP-based identity groups clients behind the same NAT/proxy and
is evadable via VPN — strong anti-abuse still wants signed cookies or accounts.
New files: `access/storage.py`, `access/identity.py`, `data/usage.db` (runtime,
should be git-ignored). `_today` is injectable for deterministic tests.

## Known limitations / future work
- **Row-level scoping** (Transport Manager → only assigned fleets/vehicles; Engineer → assigned
  tyres) is modelled in `UserContext` (assigned_fleet/vehicles/tyres) and `roles.json` `scope`,
  but **not yet enforced inside SQL** — that needs query-level filters in `database.py`, which
  was out of bounds this pass. Today the gate enforces *module* access, not *row* access.
- **Business modules without handlers**: `inventory`, `retread`, `scrap`, `claims`, `reports`,
  `exports` are permission-ready (configs + capabilities) but have no AI handlers yet — the live
  intents only cover knowledge/lookup/analytics/predictions/recommendations/compare/count.
- **Rate-limiter persistence**: in-process dict (resets on restart). `_STORE` is pluggable for
  Redis/DB + monthly/billing windows (`monthly_messages` field reserved).
- **Auth**: demo plaintext passwords in `users.json` — replace with hashed credentials / SSO and
  real session tokens for production.
- Deep prompt-level memory compression isn't injected into the pipeline prompt (that would
  require touching `build_conversation_context`/the pipeline); the structured summary is
  available and the existing history truncation remains.
