"""SchemaRegistry — the live, schema-driven map of the whole database.

This is the foundation of the Universal Database Intelligence Engine. It
introspects ``INFORMATION_SCHEMA`` ONCE (lazily, on first use) and caches a rich
model of every table: columns + types, primary key, foreign keys, the per-table
**tenant column** used for row-level security, plus a synonym / search index so
natural-language nouns ("engineer", "dealer", "branch") can be mapped to a real
table.

It deliberately knows nothing table-specific. New tables added to the database
are picked up automatically on the next ``refresh()`` (or process restart) — no
code change. Human-only knowledge (synonyms, which columns are the tenant key,
odd tenant joins) lives in ``config/db_query.json``, not here.

The registry never executes a user query; it only describes the schema. All
identifier validation for generated SQL is done against this registry, which is
what makes the compiled SQL injection-safe.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from access import config_loader


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FK:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class TableMeta:
    name: str
    columns: Dict[str, str]                       # {column: data_type}
    pk: List[str] = field(default_factory=list)
    fks: List[FK] = field(default_factory=list)
    unique_cols: set = field(default_factory=set)   # UNIQUE-constrained columns (UNI)
    indexed_cols: set = field(default_factory=set)  # indexed columns (MUL/UNI/PRI)
    row_estimate: int = 0                            # approx rows (canonical-table signal)
    tenant_col: Optional[str] = None              # direct tenant column on THIS table
    tenant_via_fk: Optional[FK] = None            # FK chain to a tenant-bearing table
    tenant_ref_column: Optional[str] = None       # tenant column on the FK's ref table

    def has_column(self, col: str) -> bool:
        return col in self.columns

    def column_type(self, col: str) -> Optional[str]:
        return self.columns.get(col)

    def is_unique(self, col: str) -> bool:
        """A '=' filter on a unique (or primary-key) column yields at most one
        row — the attribute layer uses this to decide a single-record lookup."""
        return col in self.unique_cols or col in self.pk

    @property
    def primary_key(self) -> Optional[str]:
        if self.pk:
            return self.pk[0]
        # Heuristic fallback: a column literally named "id".
        return "id" if "id" in self.columns else None

    # -----------------------------------------------------------------------
    # Compatibility properties for RelationshipPlanner (and other modules)
    # These expose the same data under names expected by the relationship planner
    # without breaking backward compatibility.
    # -----------------------------------------------------------------------
    @property
    def pk_columns(self) -> List[str]:
        """Alias for `pk` – list of primary key column names."""
        return self.pk

    @property
    def foreign_keys(self) -> List[FK]:
        """Alias for `fks` – list of foreign keys defined on this table."""
        return self.fks


# Words that carry no selective meaning when scoring table names.
_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "all", "show",
    "list", "get", "give", "me", "my", "is", "are", "with", "details",
    "detail", "info", "information", "data", "record", "records", "tbl",
    "table", "log", "details", "history", "new", "old", "copy", "backup",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", (text or "").lower()) if t]


def _singular(tok: str) -> str:
    """Cheap singularizer so 'engineers' matches 'engineer'."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("ses"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
class SchemaRegistry:
    def __init__(self, tables: Dict[str, TableMeta], synonyms: Dict[str, List[str]]):
        self.tables: Dict[str, TableMeta] = tables
        self._synonyms: Dict[str, List[str]] = synonyms
        self._token_index: Dict[str, set] = {}
        self._build_index()

    # ---- lookups ----
    def has_table(self, name: str) -> bool:
        return name in self.tables

    def table(self, name: str) -> Optional[TableMeta]:
        return self.tables.get(name)

    def has_column(self, table: str, col: str) -> bool:
        t = self.tables.get(table)
        return bool(t and t.has_column(col))

    def primary_key(self, table: str) -> Optional[str]:
        t = self.tables.get(table)
        return t.primary_key if t else None

    def fks_from(self, table: str) -> List[FK]:
        t = self.tables.get(table)
        return list(t.fks) if t else []

    def find_fk(self, table: str, ref_table: str) -> Optional[FK]:
        for fk in self.fks_from(table):
            if fk.ref_table == ref_table:
                return fk
        return None

    # ---- column-by-kind heuristics (for "in Jaipur", "pending", ...) ----
    _KIND_PATTERNS = {
        "city": (r"(?:^|_)(city|town|district)(?:_|$)",),
        "state": (r"(?:^|_)(state|province|region)(?:_|$)",),
        "status": (r"(?:^|_)(status|stage|request_status)(?:_|$)", r"^is_active$"),
        "name": (r"(?:^|_)(name|company_name|branch_name|title|label)(?:_|$)",),
        "date": (r"(?:^|_)(start_date|created|datetime_created|date|created_at)(?:_|$)",),
        "active": (r"^is_active$", r"(?:^|_)(active|status)(?:_|$)"),
    }

    def find_filter_column(self, table: str, kind: str) -> Optional[str]:
        t = self.tables.get(table)
        if not t:
            return None
        patterns = self._KIND_PATTERNS.get(kind, ())
        for pat in patterns:
            rx = re.compile(pat)
            for col in t.columns:
                if rx.search(col.lower()):
                    return col
        return None

    # ---- table search (natural-language noun -> table) ----
    def _build_index(self):
        for tname, meta in self.tables.items():
            toks = set()
            for tok in _tokenize(tname):
                if tok in _STOPWORDS:
                    continue
                toks.add(tok)
                toks.add(_singular(tok))
            for syn in self._synonyms.get(tname, []):
                for tok in _tokenize(syn):
                    toks.add(tok)
                    toks.add(_singular(tok))
            for tok in toks:
                self._token_index.setdefault(tok, set()).add(tname)

    @lru_cache(maxsize=512)
    def entity_nouns(self, table: str) -> frozenset:
        """The name + synonym tokens that NAME this table — used to tell the
        entity word ('invoice') apart from an attribute of it."""
        toks = set()
        for tok in _tokenize(table):
            if tok not in _STOPWORDS:
                toks.add(_singular(tok))
        for syn in self._synonyms.get(table, []):
            for tok in _tokenize(syn):
                toks.add(_singular(tok))
        return frozenset(toks)

    def mentions_entity_noun(self, tokens: List[str]) -> bool:
        """True if any token names a table or a configured synonym (NOT merely a
        column). Used to tell a fresh entity question ('engineer 5') apart from a
        follow-up about the current entity ('his contact?')."""
        for t in tokens:
            if _singular(t) in self._token_index or t in self._token_index:
                return True
        return False

    def rank_tables(self, raw: str):
        """Full deterministic ranking with a per-table score BREAKDOWN
        (table_ranker.Candidate list). The breakdown explains WHY a table won —
        used by the planner's debug log."""
        from access import table_ranker          # lazy: avoid import cycle
        return table_ranker.rank(raw or "", self)

    def search_tables(self, tokens, limit: int = 6, raw: str = None):
        """Rank candidate tables, best-first, as ``[(table, score), ...]``.

        Delegates to the deterministic ``table_ranker`` (exact/alias/normalized
        name matches beat synonyms beat semantic similarity). ``raw`` is the
        original query string the ranker needs (to match names the user typed
        verbatim); when omitted it is reconstructed from ``tokens`` for the
        cheap boolean-gate callers."""
        if raw is None:
            raw = " ".join(tokens) if tokens else ""
        cands = self.rank_tables(raw)
        return [(c.table, float(c.score)) for c in cands][:limit]

    @lru_cache(maxsize=1)
    def _synonym_phrase_map(self):
        out: Dict[str, set] = {}
        for tname, syns in self._synonyms.items():
            toks = set()
            for syn in syns:
                for tok in _tokenize(syn):
                    toks.add(_singular(tok))
            out[tname] = toks
        return out


# ---------------------------------------------------------------------------
# Build (single introspection pass) + caching
# ---------------------------------------------------------------------------
def _detect_tenant(meta: TableMeta, tenant_cols: List[str], overrides: dict,
                   anchor: dict, all_tables: Dict[str, TableMeta]):
    """Fill meta.tenant_col / tenant_via_fk for row-level security."""
    ov = overrides.get(meta.name)
    if ov:
        if ov.get("column") and meta.has_column(ov["column"]):
            meta.tenant_col = ov["column"]
            return
        via = ov.get("via_fk")
        if via:
            meta.tenant_via_fk = FK(via["column"], via["ref_table"], via["ref_column"])
            meta.tenant_ref_column = via.get("ref_tenant_column")
            return

    # 1. Direct tenant column present on the table.
    for col in tenant_cols:
        if meta.has_column(col):
            meta.tenant_col = col
            return

    # 2. FK chain to a table that itself carries a tenant column.
    for fk in meta.fks:
        ref = all_tables.get(fk.ref_table)
        if ref:
            for col in tenant_cols:
                if ref.has_column(col):
                    meta.tenant_via_fk = fk
                    meta.tenant_ref_column = col
                    return

    # 3. Implicit FK to the anchor table (e.g. *.vehicle_id -> vehicles).
    anchor_tbl = (anchor or {}).get("table")
    anchor_col = (anchor or {}).get("tenant_column")
    if anchor_tbl and anchor_col and anchor_tbl in all_tables:
        implied = anchor_tbl.rstrip("s") + "_id"   # vehicles -> vehicle_id
        for cand in (implied, anchor_tbl + "_id"):
            if meta.has_column(cand) and all_tables[anchor_tbl].has_column(anchor_col):
                meta.tenant_via_fk = FK(cand, anchor_tbl, "id")
                meta.tenant_ref_column = anchor_col
                return


def _build() -> SchemaRegistry:
    """One-time introspection of columns, PKs and FKs for the whole schema."""
    from database import execute_query

    col_df = execute_query(
        """
        SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE, COLUMN_KEY
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_SCHEMA = DATABASE()
        ORDER BY TABLE_NAME, ORDINAL_POSITION
        """
    )
    fk_df = execute_query(
        """
        SELECT TABLE_NAME, COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME
        FROM INFORMATION_SCHEMA.KEY_COLUMN_USAGE
        WHERE TABLE_SCHEMA = DATABASE() AND REFERENCED_TABLE_NAME IS NOT NULL
        """
    )

    tables: Dict[str, TableMeta] = {}
    for _, r in col_df.iterrows():
        tname = str(r["TABLE_NAME"])
        meta = tables.get(tname)
        if meta is None:
            meta = TableMeta(name=tname, columns={})
            tables[tname] = meta
        cname = str(r["COLUMN_NAME"])
        meta.columns[cname] = str(r["DATA_TYPE"])
        key = str(r["COLUMN_KEY"])
        if key == "PRI":
            meta.pk.append(cname)
            meta.indexed_cols.add(cname)
        elif key == "UNI":
            meta.unique_cols.add(cname)
            meta.indexed_cols.add(cname)
        elif key == "MUL":
            meta.indexed_cols.add(cname)

    if fk_df is not None and not fk_df.empty:
        for _, r in fk_df.iterrows():
            meta = tables.get(str(r["TABLE_NAME"]))
            if meta is not None:
                meta.fks.append(FK(
                    str(r["COLUMN_NAME"]),
                    str(r["REFERENCED_TABLE_NAME"]),
                    str(r["REFERENCED_COLUMN_NAME"]),
                ))

    # Approximate row counts — a schema-driven signal for which table is the
    # CANONICAL home of an attribute (the primary registry is the big table),
    # used to disambiguate a bare attribute lookup like "serial number X".
    try:
        rows_df = execute_query(
            "SELECT TABLE_NAME, TABLE_ROWS FROM INFORMATION_SCHEMA.TABLES "
            "WHERE TABLE_SCHEMA = DATABASE()"
        )
        if rows_df is not None and not rows_df.empty:
            for _, r in rows_df.iterrows():
                m = tables.get(str(r["TABLE_NAME"]))
                if m is not None:
                    try:
                        m.row_estimate = int(r["TABLE_ROWS"] or 0)
                    except (TypeError, ValueError):
                        m.row_estimate = 0
    except Exception:
        pass

    cfg = config_loader.db_query()
    tenant_cols = cfg.get("tenant_columns", ["tp_entity_id"])
    overrides = cfg.get("tenant_overrides", {})
    anchor = cfg.get("tenant_anchor", {})
    for meta in tables.values():
        _detect_tenant(meta, tenant_cols, overrides, anchor, tables)

    synonyms = cfg.get("table_synonyms", {})
    return SchemaRegistry(tables, synonyms)


# Process-wide cached singleton. Lazy: built on first universal query, so app
# startup and the tyre handlers pay nothing for it.
_REGISTRY: Optional[SchemaRegistry] = None


def get() -> SchemaRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = _build()
    return _REGISTRY


def refresh() -> SchemaRegistry:
    """Rebuild from the live schema (admin/dev — picks up new tables)."""
    global _REGISTRY
    config_loader.db_query.cache_clear()
    try:
        from database import get_schema_map
        get_schema_map.cache_clear()
    except Exception:
        pass
    _REGISTRY = _build()
    return _REGISTRY