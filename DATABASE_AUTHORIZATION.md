# Authorization-First Database Access — Row-Level Security

_Date: 2026-06-25. Builds on the Enterprise Access Layer (`ENTERPRISE_LAYER.md`).
The AI pipeline, intent detection, RAG, prompt builder and session memory are
**unchanged**; this pass adds the row-level enforcement the prior pass left as
"future work"._

---

## 1. Root cause analysis

The prior enterprise layer enforced **module-level** access only: the gate
checked `role ∩ plan` for an intent's capability, then the pipeline ran the
**same unscoped SQL for every authorized user**. `database.py` had no notion of
*which rows* a user could see — `get_tyres()` / `get_tyre_data()` returned the
whole fleet (84,804 tyres / 561,938 history rows) to anyone who passed the gate.

Concretely, the gap was:

- `UserContext` modelled `assigned_vehicles` / `assigned_tyres` and `roles.json`
  declared a `scope` per role, but **nothing translated that into SQL**.
- A Transport Manager assigned to one vehicle, or a Tyre Engineer assigned three
  tyres, could read the entire fleet — a row-level confidentiality breach even
  though the *module* check passed.
- There was no defense-in-depth: the single gate was the only check; any code
  path that reached `database.py` directly was unauthorized-by-omission.

Root cause: **authorization stopped at the table/module boundary and never
reached the row boundary, and the data layer was authorization-unaware.**

---

## 2. Authorization flow (as implemented)

```
User query
  → Authentication                 access/auth.py            (UserContext)
  → Cheap regex intent             detect_query_intent       (unchanged)
  → ACCESS GATE                    access/gate.py
        role ∩ plan capability  +  daily quota
  → DATABASE AUTHORIZATION         access/db_planner.py  →  access/db_authorization.py
        • requires_db?            (non-DB intents short-circuit)
        • intent → data domain → base table + capability   (config/data_access.json)
        • SCHEMA-AWARE check      base table + scope columns exist  (live introspection)
        • capability RE-CHECK     role ∩ plan          (recomputed — defense in depth)
        • ROW-LEVEL DataScope     access/data_scope.py   (fail-closed)
  → SQL GENERATION + EXECUTION     database.py  (scope injected as WHERE fragment)
  → Prompt builder / LLM           (unchanged — explains rows, never decides access)
```

The LLM never decides access. A denied request never generates SQL.

---

## 3. Database planner improvements

`access/db_planner.py` is **schema-aware, not table-specific**:

- Intents map to **data domains** in `config/data_access.json`; each domain
  declares its `base_table`, required `capability`, `scope_columns`, and an
  `entity_scope` join. New tables are onboarded by adding a domain to the
  config — no code branch.
- Before any SQL, the planner verifies (against the **live** introspected schema,
  `database.get_schema_map()`, cached) that the base table and the scope columns
  actually exist. Missing → fail with a "not available in schema" message;
  introspection unavailable (DB down) → degrade gracefully rather than wrongly
  deny (the SQL-layer scope guard still applies).
- Non-DB intents (`knowledge`, `greeting`, `general`, `follow_up`) short-circuit
  with `requires_db = False`, so glossary/knowledge answers never touch the DB.

This replaces keyword-based access routing with a config + schema-driven plan,
while leaving the regression-sensitive intent detector untouched.

### Row-Level Security — `access/data_scope.py`

`DataScope` turns a user into a SQL `WHERE` fragment injected at build time, so
unauthorized rows are **never fetched** (no fetch-then-filter):

| Role scope (`roles.json`) | DataScope kind | SQL effect on `tyre_history_log` |
|---|---|---|
| `all` (administrator) | `unrestricted` | no filter |
| `organization` (fleet/store mgr) | `entity` | `vehicle_id IN (SELECT id FROM vehicles WHERE tp_entity_id = :scope_entity)` |
| `assigned` (transport mgr) | `assigned` | `vehicle_id IN (:scope_v0,…)` |
| `assigned` (tyre engineer) | `assigned` | `tyre_id IN (:scope_t0,…)` |
| `self` (member) | `assigned` | `tyre_id IN (…)` |
| `none` (guest) | `blocked` | `1=0` (and denied before SQL) |

**Fail-closed:** an organization user with no `entity_id`, or an assigned user
with nothing assigned, collapses to `1=0` (zero rows) — never to "everything".
Scope params are namespaced `scope_*` so they never collide with query params,
and `scope.cache_key()` is folded into the app's DB cache key so two users can
never share a cached result set.

---

## 4. Files

**New**
- `access/data_scope.py` — `DataScope` row-level primitive (SQL fragments, fail-closed, cache key).
- `access/db_authorization.py` — capability re-check (defense in depth) + scope resolution.
- `access/db_planner.py` — schema-aware universal planner (intent → domain → table → scope).
- `config/data_access.json` — domain map (table, capability, scope columns, entity join).
- `tests/test_db_authorization.py` — 23 hermetic unit tests.
- `tests/test_row_level_security_live.py` — 14 live DB isolation/regression tests.

**Modified**
- `database.py` — optional `scope=` on `get_tyre_data`, `get_tyres`, `count_tyres`,
  `get_fleet_total`, `get_tyres_sample`; `_apply_scope()` injector; cached
  `get_schema_map()` / `table_exists()` / `table_columns()`. **Backward
  compatible:** `scope=None` ⇒ no restriction (legacy callers unchanged).
- `access/user_context.py` — `entity_id` field + `scope_kind` + `data_scope()`.
- `access/auth.py` — threads `entity_id` from the user record.
- `access/config_loader.py` — `data_access()` loader (+ in `reload()`).
- `config/users.json` — real `entity_id` (=1) and disjoint assignments for demo roles.
- `app.py` — `_active_scope()` helper; scope + scope-aware cache key in
  `safe_get_tyre_data` / `safe_get_tyres`; new `safe_get_fleet_total`;
  DB-authorization planner check after the gate.

---

## 5. Security validation results (live DB)

Proven against the real production schema (170 tables, `tyre_history_log` =
561,938 rows). Isolation is enforced **in the SQL**, verified by re-querying
`vehicles` for foreign-entity leakage:

- **Administrator** → whole fleet (`get_fleet_total` > 50,000). ✅
- **Fleet Manager (entity 1)** → strict subset of global; every returned row's
  `vehicle_id` belongs to `tp_entity_id = 1` (0 foreign-entity rows). ✅
- **Transport Manager** → only vehicle 59 (`{vehicle_id} == {59}`). ✅
- **Tyre Engineer** → only tyres ⊆ {203, 205, 210}; cannot look up tyre 204
  (returns empty, no existence leak). ✅
- **Member** → isolated from the engineer's tyres and vice-versa. ✅
- **Guest / blocked scope** → `get_tyres` empty, `get_fleet_total` == 0, and the
  planner denies the request before SQL. ✅
- **Empty results** → handlers already return "not found / no matching records";
  scope-filtered misses ride the same path (no hallucination). ✅

---

## 6. End-to-end tests for every role

`tests/test_db_authorization.py` (hermetic, no DB) — **23/23 passing**: DataScope
SQL for every kind + fail-closed; `data_scope()` per role
(admin/fleet/transport/engineer/member/guest); `authorize()` capability decisions
(guest denied, member denied predictions by role, store denied tyre_lookup by
role, admin unrestricted); planner non-DB routing.

`tests/test_row_level_security_live.py` (live DB) — **14/14 passing**: per-role
isolation above, planner schema-awareness, guest denial, and regression.

```
unit:  23 passed, 0 failed
live:  14 passed, 0 failed
```

Run:
```
venv/Scripts/python.exe tests/test_db_authorization.py
venv/Scripts/python.exe tests/test_row_level_security_live.py
```

---

## 7. Regression results

- **Backward compatibility:** every `database.py` function keeps its old
  signature; `scope=None` reproduces the prior unscoped result
  (`test_regression_no_scope_equals_unrestricted` ✅).
- **Pipeline untouched:** intent detection, glossary/knowledge router, RAG,
  prompt builder, reasoning engine, session memory, rate limiter, auth and
  subscription gate are unchanged. All DB reads already funnelled through
  `safe_get_tyre_data` / `safe_get_tyres` / `get_fleet_total`, so enforcement was
  added at those three choke points with no handler changes.
- **Headless boot:** `streamlit run app.py` starts cleanly, no errors.
- **Compile/import:** `py_compile` + import of `app.py`, `database.py` and the
  whole `access/` package succeed (no circular imports).

---

## Scope & honest limitations

- Row-level enforcement is **live for the tyre domain** (`tyre_history_log`),
  which is the only domain with AI handlers today. The planner + `DataScope` +
  `config/data_access.json` are **designed to extend** to dealers, branches,
  scrap, retread, claims, inventory, etc.: add a domain (base table + scope
  columns + entity join) and a handler. Those domains are not yet wired because
  they have no AI handlers (same boundary noted in `ENTERPRISE_LAYER.md`).
- `entity` scope keys on `vehicles.tp_entity_id` — the real tenant column.
  Dealer/scrap/retread domains will key on `dealer_id` / `entity_id` analogously.
- Demo identities use plaintext passwords (`users.json`); production needs hashed
  credentials/SSO and a real `entity_id` from the directory, exactly as before.
