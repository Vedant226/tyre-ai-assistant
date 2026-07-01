"""Database Authorization — the last gate before SQL is generated.

This sits AFTER the pre-pipeline access gate (permission + quota) and is
deliberately independent of it: **defense in depth**. Even if a caller forgets
the gate, no SQL runs for a user who lacks the capability, and every query is
bound to a row-level ``DataScope``.

Responsibilities (and ONLY these):
  1. Re-validate the capability required to read a data domain
     (role ∩ plan) — recomputed here, not trusted from upstream.
  2. Resolve the user's row-level ``DataScope`` and fail closed.

It never decides *whether a question needs the database* (that's the planner)
and it never builds SQL (that's ``database.py``). It returns a decision +
the scope to apply.
"""
import fnmatch
from dataclasses import dataclass
from typing import Optional

from access import config_loader, permissions
from access.data_scope import DataScope


@dataclass
class DbAuthorization:
    allowed: bool
    reason: str                 # "ok" | "role" | "subscription" | "scope"
    capability: str
    scope: Optional[DataScope] = None
    message: str = ""


def _denial_message(reason, capability, user):
    cap = capability.replace("_", " ")
    if reason == "role":
        return (
            f"🔒 Your role (**{user.role_label}**) isn't authorized for "
            f"**{cap}** data. Contact your administrator if you need it."
        )
    if reason == "subscription":
        return (
            f"🔒 **{cap.title()}** data isn't included in your "
            f"**{user.plan_label}** plan."
        )
    if reason == "scope":
        return (
            "🔒 Your account has no data records assigned to it yet, so there "
            "is nothing to query. Contact your administrator to be linked to a "
            "fleet, vehicles, or tyres."
        )
    return "🔒 Access denied."


def authorize(user, capability):
    """Authorize DB access for ``capability`` and resolve the row scope.

    Returns a DbAuthorization. Quota is NOT touched here.
    """
    # 1. Capability (role ∩ plan), recomputed — never trusted from the gate.
    allowed, why = permissions.check_capability(user.role, user.plan, capability)
    if not allowed:
        return DbAuthorization(
            allowed=False,
            reason=why,
            capability=capability,
            scope=DataScope.blocked(),
            message=_denial_message(why, capability, user),
        )

    # 2. Row-level scope. Fail closed: a blocked scope means no rows are
    #    reachable, so deny rather than run a guaranteed-empty query.
    scope = user.data_scope()
    if scope.is_blocked:
        return DbAuthorization(
            allowed=False,
            reason="scope",
            capability=capability,
            scope=scope,
            message=_denial_message("scope", capability, user),
        )

    return DbAuthorization(
        allowed=True,
        reason="ok",
        capability=capability,
        scope=scope,
        message="",
    )


def capability_for_table(table):
    """Which capability a resolved table requires.

    Sensitive tables (claims / inventory / scrap / retread) keep their existing,
    specific capability so role∩plan still gates them exactly as before. Every
    other table needs the generic ``db_query`` capability — which guests never
    have, so the universal engine is closed to them by default.

    Driven entirely by ``config/db_query.json`` (glob patterns), so a newly
    added sensitive table is governed by config, not code.
    """
    cfg = config_loader.db_query()
    sensitive = cfg.get("sensitive_tables", {})
    # Exact match wins over a glob, and a more specific glob is tried first by
    # iterating in declared order.
    if table in sensitive:
        return sensitive[table]
    for pattern, cap in sensitive.items():
        if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(table, pattern):
            return cap
    return cfg.get("default_capability", "db_query")


def authorize_table(user, table):
    """Authorize a universal-engine read of ``table``: resolve the table's
    required capability, then reuse the standard capability + row-scope check."""
    return authorize(user, capability_for_table(table))
