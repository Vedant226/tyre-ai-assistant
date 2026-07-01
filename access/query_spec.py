"""QuerySpec — the canonical, structured representation of a database question.

Both halves of the universal engine speak this one shape:
  * the Entity Resolver PRODUCES a QuerySpec from natural language;
  * the SQL Compiler CONSUMES a QuerySpec and emits parameterized SQL.

It is intentionally a dumb, validated-elsewhere data container. ``from_json``
is tolerant — it never raises on malformed LLM output; it coerces what it can
and drops the rest. Real safety (identifier allow-listing, op allow-listing,
LIMIT capping) is enforced by ``sql_compiler`` against the live SchemaRegistry,
so a bad spec produces *no SQL*, never unsafe SQL.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple


OP_ALLOWLIST = {
    "=", "!=", "<", "<=", ">", ">=", "LIKE", "IN", "IS NULL", "IS NOT NULL",
}
AGG_ALLOWLIST = {"count", "sum", "avg", "min", "max"}

DEFAULT_LIMIT = 25
MAX_LIMIT = 200


@dataclass
class Filter:
    col: str
    op: str
    val: Any = None


@dataclass
class Join:
    table: str
    left_col: str
    right_col: str


@dataclass
class QuerySpec:
    table: str
    columns: List[str] = field(default_factory=lambda: ["*"])
    filters: List[Filter] = field(default_factory=list)
    group_by: List[str] = field(default_factory=list)
    order_by: List[Tuple[str, str]] = field(default_factory=list)   # (col, ASC|DESC)
    agg: Optional[str] = None
    agg_col: Optional[str] = None
    limit: int = DEFAULT_LIMIT
    joins: List[Join] = field(default_factory=list)
    assumptions: List[str] = field(default_factory=list)
    # Free-form hint for the handler: "lookup" | "list" | "count" | "aggregate".
    shape: str = "list"
    # Phase 3: when table selection is genuinely ambiguous the resolver asks
    # instead of guessing. The handler returns the clarifying question.
    needs_clarification: bool = False
    candidates: List[str] = field(default_factory=list)
    # DBIE: a multi-table "complete details" report assembled by the handler from
    # this base row + its related tables (parents via FK, children via back-ref).
    report: bool = False
    entity_noun: str = ""

    # ------------------------------------------------------------------
    @classmethod
    def from_json(cls, raw: Any) -> Optional["QuerySpec"]:
        """Build a QuerySpec from loosely-typed (LLM) JSON. Never raises;
        returns None only when there is no usable table name at all."""
        if not isinstance(raw, dict):
            return None
        table = raw.get("table") or raw.get("table_name")
        if not isinstance(table, str) or not table.strip():
            return None

        spec = cls(table=table.strip())

        cols = raw.get("columns")
        if isinstance(cols, list) and cols:
            clean = [str(c).strip() for c in cols if str(c).strip()]
            spec.columns = clean or ["*"]
        elif isinstance(cols, str) and cols.strip():
            spec.columns = [cols.strip()]

        for f in raw.get("filters") or []:
            if not isinstance(f, dict):
                continue
            col = f.get("col") or f.get("column")
            op = (f.get("op") or "=").upper() if isinstance(f.get("op"), str) else "="
            if op not in OP_ALLOWLIST:
                op = "="
            if isinstance(col, str) and col.strip():
                spec.filters.append(Filter(col.strip(), op, f.get("val", f.get("value"))))

        gb = raw.get("group_by")
        if isinstance(gb, list):
            spec.group_by = [str(c).strip() for c in gb if str(c).strip()]
        elif isinstance(gb, str) and gb.strip():
            spec.group_by = [gb.strip()]

        for ob in raw.get("order_by") or []:
            if isinstance(ob, (list, tuple)) and ob:
                col = str(ob[0]).strip()
                direction = (str(ob[1]).upper() if len(ob) > 1 else "ASC")
            elif isinstance(ob, dict):
                col = str(ob.get("col") or ob.get("column") or "").strip()
                direction = str(ob.get("dir") or ob.get("direction") or "ASC").upper()
            elif isinstance(ob, str):
                col, direction = ob.strip(), "ASC"
            else:
                continue
            if col:
                spec.order_by.append((col, "DESC" if direction == "DESC" else "ASC"))

        agg = raw.get("agg")
        if isinstance(agg, str) and agg.lower() in AGG_ALLOWLIST:
            spec.agg = agg.lower()
        ac = raw.get("agg_col")
        if isinstance(ac, str) and ac.strip():
            spec.agg_col = ac.strip()

        try:
            spec.limit = int(raw.get("limit", DEFAULT_LIMIT))
        except (TypeError, ValueError):
            spec.limit = DEFAULT_LIMIT

        for j in raw.get("joins") or []:
            if isinstance(j, dict):
                jt = j.get("table")
                lc = j.get("left_col") or j.get("left")
                rc = j.get("right_col") or j.get("right")
                if all(isinstance(x, str) and x.strip() for x in (jt, lc, rc)):
                    spec.joins.append(Join(jt.strip(), lc.strip(), rc.strip()))

        if isinstance(raw.get("assumptions"), list):
            spec.assumptions = [str(a) for a in raw["assumptions"]]
        if isinstance(raw.get("shape"), str):
            spec.shape = raw["shape"]
        return spec

    def describe(self) -> str:
        """Human-readable echo of the interpreted query (for transparency)."""
        bits = []
        if self.agg:
            bits.append(f"{self.agg}({self.agg_col or '*'})")
        bits.append(f"from {self.table}")
        if self.filters:
            conds = []
            for f in self.filters:
                if f.op in ("IS NULL", "IS NOT NULL"):
                    conds.append(f"{f.col} {f.op}")
                else:
                    conds.append(f"{f.col} {f.op} {f.val}")
            bits.append("where " + " and ".join(conds))
        if self.group_by:
            bits.append("grouped by " + ", ".join(self.group_by))
        if self.order_by:
            bits.append("ordered by " + ", ".join(f"{c} {d}" for c, d in self.order_by))
        return " ".join(bits)
