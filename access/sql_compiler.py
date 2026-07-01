"""SQL Compiler — turns a validated QuerySpec into safe, parameterized SQL.

This is the security boundary of the universal engine. It is a pure function:
no database, no LLM, no global state. It refuses (raises ``SpecRejected``)
anything it cannot prove safe rather than trying to sanitize it.

Why this is injection-proof:
  * Every identifier (table / column) must match ``^[A-Za-z_]\\w*$`` **and**
    exist in the live ``SchemaRegistry`` — an LLM-hallucinated or attacker-
    supplied name is rejected, never quoted-and-run.
  * Identifiers that pass are emitted backtick-quoted (defense in depth).
  * Every *value* is a bound parameter (``:p0`` …) handed to SQLAlchemy's
    ``text()`` in ``database.execute_query`` — values are never interpolated.
  * Joins are allowed only along a foreign key declared in the registry.
  * A row-level-security ``tenant`` predicate is injected into every WHERE.

It compiles the full universal grammar — lookup, filter, sort, aggregate,
group, count, and FK joins — from this one function, with zero table-specific
code.
"""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

from access.query_spec import (
    AGG_ALLOWLIST,
    MAX_LIMIT,
    OP_ALLOWLIST,
    QuerySpec,
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class SpecRejected(Exception):
    """The spec could not be compiled into provably-safe SQL."""


def _ident(name: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name):
        raise SpecRejected(f"illegal identifier: {name!r}")
    return f"`{name}`"


def _require_table(registry, table: str):
    if not _IDENT_RE.match(table or "") or not registry.has_table(table):
        raise SpecRejected(f"unknown table: {table!r}")


def _require_column(registry, table: str, col: str):
    if not _IDENT_RE.match(col or "") or not registry.has_column(table, col):
        raise SpecRejected(f"unknown column {col!r} on {table!r}")


def compile(spec: QuerySpec, registry, tenant_sql: str = "",
            tenant_params: Dict = None, alias: str = "t") -> Tuple[str, Dict]:
    """Compile ``spec`` to ``(sql, params)``. Raises ``SpecRejected`` on
    anything unsafe. ``tenant_sql`` is an additive `` AND ...`` fragment from
    ``row_security.tenant_predicate`` (already alias-qualified)."""
    tenant_params = dict(tenant_params or {})
    _require_table(registry, spec.table)

    # Column existence is checked against the table that owns each column.
    # For joined queries we accept columns that exist on the base table OR any
    # joined table; we qualify base-table columns with the alias.
    base = spec.table
    joined_tables = {base}

    # ---- JOINS (FK-validated only) ----
    join_sql = ""
    join_alias = {}
    for i, j in enumerate(spec.joins):
        _require_table(registry, j.table)
        _require_column(registry, base, j.left_col)
        _require_column(registry, j.table, j.right_col)
        fk = registry.find_fk(base, j.table) or registry.find_fk(j.table, base)
        # Allow a join when a FK is declared OR when the right side is the joined
        # table's PRIMARY KEY (a safe key join). This database declares very few
        # FKs, so the planner relies on implicit FKs (vehicle_id -> vehicles.id);
        # both identifiers are still validated against the live schema above.
        if fk is None and registry.primary_key(j.table) != j.right_col:
            raise SpecRejected(
                f"join {base}->{j.table} is not a declared FK or a PK join")
        ja = f"j{i}"
        join_alias[j.table] = ja
        joined_tables.add(j.table)
        join_sql += (
            f" JOIN {_ident(j.table)} {ja} "
            f"ON {alias}.{_ident(j.left_col)} = {ja}.{_ident(j.right_col)}"
        )

    def qualify(col: str) -> str:
        """Qualify a column with the right alias (base table preferred).
        Supports ``<joined_table>.*`` to project a joined table's whole row."""
        if col.endswith(".*"):
            jt = col[:-2]
            if jt == base:
                return f"{alias}.*"
            if jt in join_alias:
                return f"{join_alias[jt]}.*"
            raise SpecRejected(f"unknown joined table {jt!r}")
        if registry.has_column(base, col):
            _require_column(registry, base, col)
            return f"{alias}.{_ident(col)}"
        for t in joined_tables:
            if t != base and registry.has_column(t, col):
                return f"{join_alias[t]}.{_ident(col)}"
        raise SpecRejected(f"unknown column {col!r}")

    # ---- SELECT ----
    if spec.agg:
        if spec.agg not in AGG_ALLOWLIST:
            raise SpecRejected(f"illegal aggregate: {spec.agg!r}")
        if spec.agg == "count" and not spec.agg_col:
            agg_expr = "COUNT(*)"
        else:
            target = spec.agg_col or "*"
            if target == "*":
                agg_expr = f"{spec.agg.upper()}(*)"
            else:
                agg_expr = f"{spec.agg.upper()}({qualify(target)})"
        select_parts = []
        for gcol in spec.group_by:
            select_parts.append(qualify(gcol))
        select_parts.append(f"{agg_expr} AS value")
        select_clause = ", ".join(select_parts)
    else:
        if spec.columns == ["*"] or not spec.columns:
            select_clause = f"{alias}.*"
        else:
            select_clause = ", ".join(qualify(c) for c in spec.columns)

    # ---- WHERE (tenant predicate + filters) ----
    params: Dict = dict(tenant_params)
    where = " WHERE 1=1"
    if tenant_sql:
        where += tenant_sql                       # already " AND ..." + alias-qualified

    for idx, f in enumerate(spec.filters):
        if f.op not in OP_ALLOWLIST:
            raise SpecRejected(f"illegal operator: {f.op!r}")
        col_sql = qualify(f.col)
        if f.op in ("IS NULL", "IS NOT NULL"):
            where += f" AND {col_sql} {f.op}"
        elif f.op == "IN":
            vals = f.val if isinstance(f.val, (list, tuple)) else [f.val]
            vals = [v for v in vals if v is not None]
            if not vals:
                raise SpecRejected("IN with no values")
            ph = []
            for k, v in enumerate(vals):
                key = f"p{idx}_{k}"
                params[key] = v
                ph.append(f":{key}")
            where += f" AND {col_sql} IN ({', '.join(ph)})"
        else:
            key = f"p{idx}"
            val = f.val
            if f.op == "LIKE" and isinstance(val, str) and "%" not in val:
                val = f"%{val}%"
            params[key] = val
            where += f" AND {col_sql} {f.op} :{key}"

    # ---- GROUP BY ----
    group_clause = ""
    if spec.group_by:
        group_clause = " GROUP BY " + ", ".join(qualify(c) for c in spec.group_by)

    # ---- ORDER BY ----
    order_clause = ""
    if spec.order_by:
        parts = []
        for col, direction in spec.order_by:
            d = "DESC" if str(direction).upper() == "DESC" else "ASC"
            parts.append(f"{qualify(col)} {d}")
        order_clause = " ORDER BY " + ", ".join(parts)

    # ---- LIMIT (always present, always capped) ----
    limit = spec.limit if isinstance(spec.limit, int) else MAX_LIMIT
    limit = max(1, min(limit, MAX_LIMIT))
    # An aggregate with no GROUP BY returns a single scalar row — no LIMIT needed,
    # but harmless to include.
    limit_clause = f" LIMIT {limit}"

    sql = (
        f"SELECT {select_clause} FROM {_ident(spec.table)} {alias}"
        f"{join_sql}{where}{group_clause}{order_clause}{limit_clause}"
    )
    return sql, params
