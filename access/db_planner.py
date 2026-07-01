"""Universal, schema-aware Database Planner.

Given a user + the cheap regex intent (+ its metadata), the planner decides:

  * Does this question require the database at all?
  * Which DATA DOMAIN (and therefore base table) does it map to?
  * Which capability is required to read it?
  * Is the user authorized, and with what row-level ``DataScope``?

It is **schema-aware, not table-specific**: domains are declared in
``config/data_access.json`` and the planner verifies — against the live
introspected schema — that a domain's base table and its scope columns
actually exist before any SQL is generated. New tables are onboarded by adding
a domain to the config, not by adding code branches. This replaces keyword
routing for the authorization decision while leaving the existing intent
detector (regression-sensitive) untouched.

The planner does NOT execute SQL. It returns a ``QueryPlan`` whose ``scope`` is
threaded into ``database.py`` so unauthorized rows are never fetched.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from access import config_loader, db_authorization
from access.data_scope import DataScope


@dataclass
class QueryPlan:
    requires_db: bool
    allowed: bool
    intent: str
    domain: str = ""
    capability: str = "knowledge"
    base_table: Optional[str] = None
    scope: DataScope = field(default_factory=DataScope.blocked)
    reason: str = "ok"          # ok|role|subscription|scope|schema|no_db
    message: str = ""
    notes: List[str] = field(default_factory=list)


def _schema_ok(base_table, domain_cfg):
    """Schema-awareness: confirm the base table and the columns the scope will
    reference exist. Tolerant when introspection is unavailable (DB down) — we
    don't want a transient schema read to wrongly deny an authorized user; the
    SQL layer's scope guard still applies. Returns (ok, note)."""
    if not base_table:
        return True, ""
    try:
        from database import table_exists, table_columns
    except Exception:
        return True, "schema introspection unavailable; skipped check"

    try:
        if not table_exists(base_table):
            return False, f"base table '{base_table}' not found in schema"
        cols = set(table_columns(base_table))
        for _, col in (domain_cfg.get("scope_columns") or {}).items():
            if col not in cols:
                return False, f"scope column '{col}' missing on '{base_table}'"
        ent = domain_cfg.get("entity_scope")
        if ent:
            jt = ent.get("join_table")
            if jt and not table_exists(jt):
                return False, f"entity join table '{jt}' not found"
    except Exception as e:  # introspection blew up — degrade, don't hard-deny
        return True, f"schema check skipped ({e})"
    return True, ""


def plan(user, intent, metadata=None) -> QueryPlan:
    cfg = config_loader.data_access()

    # 0. Universal DB query — the target table isn't known until the resolver
    #    runs inside the handler, so the table-specific capability + row-scope
    #    check (db_authorization.authorize_table) happens there. We pass through
    #    here; the pre-pipeline gate has already enforced the generic 'db_query'
    #    capability, so guests are still blocked before this point.
    if intent == "db_query":
        return QueryPlan(
            requires_db=True, allowed=True, intent=intent,
            domain="universal", capability="db_query", base_table=None,
            scope=DataScope.unrestricted(), reason="ok",
            notes=["universal engine: table resolved + authorized in handler"],
        )

    # 1. Non-DB intents (knowledge/greeting/general/follow_up) — no SQL at all.
    if intent in cfg.get("non_db_intents", []):
        return QueryPlan(
            requires_db=False, allowed=True, intent=intent,
            domain="", capability="knowledge",
            scope=DataScope.blocked(), reason="no_db",
        )

    domain = cfg.get("intent_domain", {}).get(intent)
    if not domain:
        # Unknown intent → treat as non-DB knowledge (safe default).
        return QueryPlan(
            requires_db=False, allowed=True, intent=intent,
            capability="knowledge", scope=DataScope.blocked(), reason="no_db",
            notes=[f"intent '{intent}' has no data domain; routed as knowledge"],
        )

    domain_cfg = cfg.get("domains", {}).get(domain, {})
    capability = domain_cfg.get("capability", "knowledge")
    base_table = domain_cfg.get("base_table")

    # schema_info (db_info): describes capabilities, reads no rows.
    requires_db = base_table is not None

    # 2. Schema-awareness check.
    schema_ok, note = _schema_ok(base_table, domain_cfg)
    notes = [note] if note else []
    if not schema_ok:
        return QueryPlan(
            requires_db=requires_db, allowed=False, intent=intent,
            domain=domain, capability=capability, base_table=base_table,
            scope=DataScope.blocked(), reason="schema",
            message="⚠️ That data isn't available in the current database schema.",
            notes=notes,
        )

    # 3. Authorization (capability re-check + row-level scope), fail-closed.
    if not requires_db:
        # Domain that needs the capability but reads no rows (e.g. db_info).
        from access import permissions
        ok, why = permissions.check_capability(user.role, user.plan, capability)
        if not ok:
            auth = db_authorization.authorize(user, capability)  # for the message
            return QueryPlan(
                requires_db=False, allowed=False, intent=intent, domain=domain,
                capability=capability, base_table=None,
                scope=DataScope.blocked(), reason=why, message=auth.message,
                notes=notes,
            )
        return QueryPlan(
            requires_db=False, allowed=True, intent=intent, domain=domain,
            capability=capability, base_table=None,
            scope=DataScope.unrestricted(), reason="ok", notes=notes,
        )

    auth = db_authorization.authorize(user, capability)
    return QueryPlan(
        requires_db=True,
        allowed=auth.allowed,
        intent=intent,
        domain=domain,
        capability=capability,
        base_table=base_table,
        scope=auth.scope if auth.scope is not None else DataScope.blocked(),
        reason=auth.reason,
        message=auth.message,
        notes=notes,
    )
