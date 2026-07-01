"""Generalized row-level security for the universal engine.

``DataScope`` (access/data_scope.py) is hard-wired to the tyre tables
(``vehicle_id`` / ``tyre_id`` / ``vehicles.tp_entity_id``) and stays exactly as
it is — the tyre handlers depend on it. This module generalizes the SAME idea to
**any** table, using the per-table tenant column that ``SchemaRegistry`` already
detected:

  * admin / "all" scope            -> no restriction
  * table has a direct tenant col  -> ``AND t.<col> = :scope_entity``
  * table reaches tenancy via FK    -> ``AND t.<fk> IN (SELECT <pk> FROM ref
                                        WHERE <ref_tenant> = :scope_entity)``
  * no tenant path, non-admin       -> ``AND 1=0`` and ``ok=False`` (fail closed)

Returning ``ok=False`` lets the handler deny with a clear message *before*
running a guaranteed-empty query, while the ``1=0`` fragment is defense in depth
if a caller ignores ``ok``. This is the confirmed "fail closed on un-scopable
tables" policy.

The fragment is additive (`` AND ...``) and alias-qualified, so it drops
straight into ``sql_compiler``'s ``WHERE 1=1`` exactly like ``DataScope.where``.
"""
from __future__ import annotations

from typing import Dict, Tuple


def _is_admin(user) -> bool:
    try:
        return user is not None and user.scope_kind == "all"
    except Exception:
        return False


def tenant_predicate(table: str, user, registry, alias: str = "t"
                     ) -> Tuple[str, Dict, bool, str]:
    """Return ``(sql_fragment, params, ok, reason)`` for ``table`` and ``user``.

    ``reason`` is one of: unrestricted | direct | via_fk | no_entity |
    no_tenant_path | blocked.
    """
    # Admins (scope 'all') see everything.
    if _is_admin(user):
        return "", {}, True, "unrestricted"

    if user is None:
        return " AND 1=0", {}, False, "blocked"

    scope_kind = getattr(user, "scope_kind", "none")
    if scope_kind == "none":
        return " AND 1=0", {}, False, "blocked"

    entity_id = getattr(user, "entity_id", None)
    meta = registry.table(table) if registry else None
    if meta is None:
        return " AND 1=0", {}, False, "no_tenant_path"

    # 1. Direct tenant column on the table.
    if meta.tenant_col:
        if entity_id is None:
            return " AND 1=0", {}, False, "no_entity"
        return (
            f" AND {alias}.`{meta.tenant_col}` = :scope_entity",
            {"scope_entity": entity_id},
            True,
            "direct",
        )

    # 2. Tenancy through a foreign key to a tenant-bearing table.
    if meta.tenant_via_fk and meta.tenant_ref_column:
        if entity_id is None:
            return " AND 1=0", {}, False, "no_entity"
        fk = meta.tenant_via_fk
        return (
            f" AND {alias}.`{fk.column}` IN ("
            f"SELECT `{fk.ref_column}` FROM `{fk.ref_table}` "
            f"WHERE `{meta.tenant_ref_column}` = :scope_entity)",
            {"scope_entity": entity_id},
            True,
            "via_fk",
        )

    # 3. No tenant path on this table -> fail closed for any non-admin.
    return " AND 1=0", {}, False, "no_tenant_path"
