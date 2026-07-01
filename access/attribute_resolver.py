"""Universal Attribute Resolution Engine.

The entity resolver answers *which table* a question is about. THIS layer answers
*which column* — so "show tyre with serial number E1234567" becomes
``serial_no = 'E1234567'`` instead of the old, wrong ``id = 7``.

It is schema-driven, never table-specific:
  * a natural-language attribute phrase ("serial number", "email id", "contact")
    is mapped to a REAL column on the target table, using (1) the table's own
    column names, (2) configurable alias hints in ``config/db_query.json``, and
    (3) fuzzy matching (difflib) — but only ever resolving to a column that
    actually exists (so unknown fields like "rfid" on a table without one simply
    don't match, and we never silently fall back to the primary key);
  * the value after the phrase is captured and an operator is chosen (``=`` for
    codes/emails/ids, ``LIKE`` for free-text names, plus ``BETWEEN`` / ``>`` /
    ``<`` / ``IN`` for ranges and lists);
  * typed values that need no attribute word — an email address, an Indian
    vehicle plate, a GSTIN — are detected by pattern and mapped to the matching
    column if the table has one.

Output is a list of ``Filter`` objects handed to the SQL compiler. Authorization
and row-level security are unaffected: this runs *before* SQL generation.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import List, Optional, Tuple

from access import config_loader
from access.query_spec import Filter
from access.schema_registry import _singular, _tokenize


# Words that sit between an attribute phrase and its value ("contact is 99..",
# "serial number E123", "gst no: 08..").
_CONNECTORS = r"(?:number|num|no\.?|id|code|is|are|of|with|=|:|#|\-)?"
# A value token: codes, emails, plates, gst, phone — but not a trailing comma.
_VALUE = r"['\"]?([A-Za-z0-9][A-Za-z0-9@._/\-]*)['\"]?"

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_PLATE_RE = re.compile(r"\b([A-Z]{2}\s?\d{1,2}\s?[A-Z]{1,3}\s?\d{1,4})\b", re.I)
_GST_RE = re.compile(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z]\d[A-Z\d]Z[A-Z\d])\b", re.I)

# Free-text columns that should match with LIKE rather than exact equality.
_TEXT_LIKE = ("name", "brand", "company", "title", "label", "address", "model")

# Qualifier tokens that must NOT, on their own, drive a substring column match
# ("dot code" must not resolve via "code" to "ifsc_code").
_GENERIC_TOKENS = {"code", "number", "num", "no", "id", "value", "detail",
                   "details", "with", "the", "of", "by"}

# MySQL integer column types — a string value must never be pushed onto one.
_INT_TYPES = {"int", "bigint", "smallint", "tinyint", "mediumint"}

# A value usable with a range operator (<, >, BETWEEN): a number or a date.
_RANGE_VALUE_RE = re.compile(
    r"^\d+(\.\d+)?$|^\d{4}-\d{2}-\d{2}$|^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")


def _is_range_value(v: str) -> bool:
    return bool(v and _RANGE_VALUE_RE.match(v.strip()))

# Range / list / fuzzy operator words.
_BETWEEN_RE = re.compile(r"\bbetween\s+(\S+)\s+and\s+(\S+)", re.I)
_GT_RE = re.compile(r"\b(?:greater than|more than|over|above|>)\s*(\S+)", re.I)
_LT_RE = re.compile(r"\b(?:less than|under|below|<)\s*(\S+)", re.I)
_LIKE_RE = re.compile(r"\b(?:like|containing|contains|starts? with|matching)\s+(\S+)", re.I)


def _aliases():
    return config_loader.db_query().get("attribute_aliases", {})


@lru_cache(maxsize=1024)
def resolve_column(table: str, phrase: str, strict: bool = False) -> Optional[str]:
    """Map an attribute phrase to a real column on ``table`` (or None).

    Resolution order, all schema-checked (only existing columns are returned):
      1. the phrase normalized to a column name (spaces -> underscore);
      2. configured alias hints (phrase -> candidate column fragments);
      3. a single phrase token as a substring of a column;
      4. fuzzy match.

    ``strict=True`` stops after step 2 (exact name / configured alias only). The
    relational planner uses it so "vehicle number" does NOT loosely match
    ``vehicle_id`` via the generic 'vehicle' token — it should join to
    ``vehicles.vehicle_no`` instead.
    """
    from access import schema_registry
    meta = schema_registry.get().table(table)
    if not meta:
        return None
    cols = list(meta.columns)
    cols_l = {c.lower(): c for c in cols}
    norm = re.sub(r"\s+", "_", phrase.strip().lower())

    # 1. direct / normalized column name
    if norm in cols_l:
        return cols_l[norm]
    sing = _singular(norm)
    if sing in cols_l:
        return cols_l[sing]

    # 2. alias hints from config
    for alias, fragments in _aliases().items():
        if alias == phrase.strip().lower() or alias in phrase.lower():
            for frag in fragments:
                if frag.lower() in cols_l:
                    return cols_l[frag.lower()]
            # fragment as substring of a real column ("serial" -> serial_no)
            for frag in fragments:
                for cl, orig in cols_l.items():
                    if frag.lower() in cl:
                        return orig

    if strict:
        return None

    # 3. the phrase token as a substring of a column ("serial" -> serial_no).
    #    Skip generic qualifier tokens so "dot code" doesn't match "ifsc_code".
    for tok in [norm, sing] + _tokenize(phrase):
        if len(tok) < 3 or tok in _GENERIC_TOKENS:
            continue
        for cl, orig in cols_l.items():
            if tok == cl or tok in cl.split("_"):
                return orig

    # 4. fuzzy
    match = difflib.get_close_matches(norm, list(cols_l), n=1, cutoff=0.82)
    if match:
        return cols_l[match[0]]
    return None


def _all_alias_phrases() -> List[str]:
    """Attribute phrases we look for in text, longest first so 'serial number'
    is tried before 'serial'."""
    phrases = set(_aliases().keys())
    return sorted(phrases, key=len, reverse=True)


def _type_ok(meta, col: str, value: str) -> bool:
    """Reject a string value bound to an integer column (e.g. brand_id='Michelin'),
    which would never match and signals a wrong column choice."""
    t = (meta.column_type(col) or "").lower() if meta else ""
    if t in _INT_TYPES and not re.fullmatch(r"\d+", value or ""):
        return False
    return True


def _operator_for(meta, col: str, value: str) -> str:
    if meta and col in getattr(meta, "columns", {}):
        if any(t in col.lower() for t in _TEXT_LIKE) and not value.isdigit():
            return "LIKE"
    return "="


def extract_filters(text: str, table: str, entity_nouns=None) -> List[Filter]:
    """Build attribute filters for ``table`` from ``text``. Never raises; returns
    [] when no attribute is recognised (caller then keeps id-lookup behaviour).

    ``entity_nouns`` are the table's own name/synonym tokens; an alias phrase that
    IS the entity being asked about ("show invoice 5") is skipped so the trailing
    number stays a primary-key lookup rather than an attribute value."""
    from access import schema_registry
    meta = schema_registry.get().table(table)
    if not meta:
        return []
    entity_nouns = entity_nouns or set()
    filters: List[Filter] = []
    used_spans = []

    def _claim(span):
        used_spans.append(span)

    # ---- range / comparison operators on a named attribute -----------------
    # e.g. "tyres with nsd between 2 and 5", "km greater than 100000".
    # The value MUST be numeric/date — "below reorder level" yields no filter.
    for rx, op in ((_GT_RE, ">"), (_LT_RE, "<")):
        for m in rx.finditer(text):
            phrase = _phrase_before(text, m.start())
            col = resolve_column(table, phrase) if phrase else None
            val = _clean_value(m.group(1))
            if col and _is_range_value(val):
                filters.append(Filter(col, op, val))
                _claim((m.start(), m.end()))
    for m in _BETWEEN_RE.finditer(text):
        phrase = _phrase_before(text, m.start())
        col = resolve_column(table, phrase) if phrase else None
        v1, v2 = _clean_value(m.group(1)), _clean_value(m.group(2))
        if col and _is_range_value(v1) and _is_range_value(v2):
            filters.append(Filter(col, ">=", v1))
            filters.append(Filter(col, "<=", v2))
            _claim((m.start(), m.end()))
    for m in _LIKE_RE.finditer(text):
        phrase = _phrase_before(text, m.start())
        col = resolve_column(table, phrase) if phrase else None
        if col:
            filters.append(Filter(col, "LIKE", _clean_value(m.group(1))))
            _claim((m.start(), m.end()))

    # ---- explicit "<attribute phrase> <value>" -----------------------------
    for phrase in _all_alias_phrases():
        # Don't treat the entity word itself as an attribute: in "show invoice 5"
        # the number is the invoice's id, not a value of an invoice_no column.
        if any(_singular(p) in entity_nouns for p in phrase.split()):
            continue
        col = resolve_column(table, phrase)
        if not col:
            continue
        # phrase as a word boundary, then optional connector, then a value
        pat = re.compile(re.escape(phrase) + r"\s+" + _CONNECTORS + r"\s*" + _VALUE,
                         re.I)
        for m in pat.finditer(text):
            if any(s <= m.start() < e for s, e in used_spans):
                continue
            val = _clean_value(m.group(1))
            if not val or val in ("and", "or", "with"):
                continue
            if not _type_ok(meta, col, val):
                continue        # don't push a string onto an integer column
            if not any(f.col == col for f in filters):
                filters.append(Filter(col, _operator_for(meta, col, val), val))
                _claim((m.start(), m.end()))

    # ---- typed values that need no attribute word --------------------------
    em = _EMAIL_RE.search(text)
    if em:
        c = _col_like(meta, ("email",))
        if c and not any(f.col == c for f in filters):
            filters.append(Filter(c, "=", em.group(0)))
    gm = _GST_RE.search(text)
    if gm:
        c = _col_like(meta, ("gstin", "gst_number", "gst_no"))
        if c and not any(f.col == c for f in filters):
            filters.append(Filter(c, "=", gm.group(1).upper()))
    pm = _PLATE_RE.search(text)
    if pm:
        c = _col_like(meta, ("vehicle_no", "registration_number", "reg_no"))
        if c and not any(f.col == c for f in filters):
            filters.append(Filter(c, "=", pm.group(1).replace(" ", "").upper()))

    return filters


def _col_like(meta, candidates) -> Optional[str]:
    for cand in candidates:
        if meta.has_column(cand):
            return cand
    # substring fallback
    for cand in candidates:
        for col in meta.columns:
            if cand in col.lower():
                return col
    return None


def _phrase_before(text: str, idx: int) -> str:
    """The 1-3 words immediately before position ``idx`` (the attribute name in
    'nsd greater than 5')."""
    pre = text[:idx].strip()
    toks = re.split(r"\s+", pre)[-3:]
    return " ".join(toks)


def _clean_value(v: str) -> str:
    return v.strip().strip("'\"").rstrip(".,;:?!")


# ---------------------------------------------------------------------------
# Routing helper: does this text contain an attribute/typed-value lookup at all?
# Used by app.py to decide whether to defer a query (even a tyre one) to the
# universal engine instead of the bare-id legacy handler.
# ---------------------------------------------------------------------------
_ROUTE_HINT_RE = re.compile(
    r"\b(serial|rfid|dot\s*code|email|e-?mail|contact|mobile|phone|gst|gstin|"
    r"registration|reg\s*no|chassis|invoice\s*(?:no|number)|sku|barcode|"
    r"vin|po\s*number|claim\s*(?:no|number))\b", re.I)


def mentions_attribute_lookup(text: str) -> bool:
    if not text:
        return False
    if _EMAIL_RE.search(text) or _PLATE_RE.search(text) or _GST_RE.search(text):
        return True
    return bool(_ROUTE_HINT_RE.search(text))


def _referenced_fragments(text: str):
    """Cheap pre-filter: the column-name fragments an attribute query references,
    so we only run full extraction on tables that actually have such a column."""
    low = text.lower()
    frags = set()
    for alias, fragments in _aliases().items():
        if re.search(r"\b" + re.escape(alias) + r"\b", low):
            frags.update(f.lower() for f in fragments)
    if _EMAIL_RE.search(text):
        frags.add("email")
    if _GST_RE.search(text):
        frags.update(("gstin", "gst_number", "gst_no"))
    if _PLATE_RE.search(text):
        frags.update(("vehicle_no", "registration"))
    return frags


def best_table_for_column(phrase: str):
    """For an attribute PHRASE ('serial number'), find the canonical table that
    has that column and the column name. Returns (table, column) or (None, None).
    Used for projection queries ('tell all serial numbers' -> SELECT serial_no)."""
    from access import schema_registry
    reg = schema_registry.get()
    best = None
    best_key = None
    for tname, meta in reg.tables.items():
        if re.search(r"(backup|_copy|_old|_\d|history|_log|_logs|z_|snapshot|"
                     r"_14_dec|_20jan|_22_jan|_28_dec)", tname):
            continue
        col = resolve_column(tname, phrase)
        if not col:
            continue
        key = (1 if (meta.tenant_col or meta.tenant_via_fk) else 0,
               meta.row_estimate, -len(tname))
        if best_key is None or key > best_key:
            best, best_key = (tname, col), key
    return best if best else (None, None)


def best_table_for_attributes(text: str):
    """Find the table to query when the text gives an ATTRIBUTE but no entity
    noun ("serial number ZFYBD89081", "email a@b.com"). Returns (table, filters)
    or (None, []).

    Picks deterministically: the table whose attribute column can be row-scoped
    (has a tenant path) and is the CANONICAL home (biggest current, non-archive
    table) — so a bare serial reliably lands on tyre_details.
    """
    from access import schema_registry
    reg = schema_registry.get()
    frags = _referenced_fragments(text)
    if not frags:
        return (None, [])
    best = None
    best_key = None
    # For a canonical "find by attribute" we want the current registry, not a
    # history/log/snapshot/dated/archive copy.
    for tname, meta in reg.tables.items():
        if re.search(r"(backup|_copy|_old|_\d|history|_log|_logs|z_|snapshot|"
                     r"_14_dec|_20jan|_22_jan|_28_dec)", tname):
            continue
        # Cheap gate: skip tables that have no column matching any fragment.
        if not any(fr in c.lower() for fr in frags for c in meta.columns):
            continue
        fs = extract_filters(text, tname, reg.entity_nouns(tname))
        if not fs:
            continue
        col = fs[0].col
        key = (
            len(fs),                                   # most attributes satisfied
            1 if (meta.tenant_col or meta.tenant_via_fk) else 0,  # scopable
            meta.row_estimate,                         # CANONICAL home = biggest table
            1 if meta.is_unique(col) else 0,           # then unique column
            1 if col in meta.indexed_cols else 0,      # then indexed
            -len(tname),                               # then shorter name
        )
        if best_key is None or key > best_key:
            best, best_key = (tname, fs), key
    return best if best else (None, [])
