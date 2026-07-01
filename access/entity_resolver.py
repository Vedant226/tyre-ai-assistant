"""Entity Resolver — natural language to a structured QuerySpec.

This is the "understand any question about any table" half of the engine. It is
**deterministic first, LLM second**:

  1. A fast, rule-based path handles the overwhelmingly common shapes
     ("show engineer 5", "list branches", "branches in Jaipur",
     "how many active dealers", "top 10 oldest tyres", "his contact?"). It
     never calls the model, so it is instant and fully predictable.
  2. Only when table selection is genuinely ambiguous/low-confidence does it
     fall back to the LLM — and even then the model only fills a constrained
     JSON shape over a SHORT list of candidate tables (never the full schema).
     Every identifier it returns is re-validated by ``sql_compiler`` against the
     live schema, so the model's worst case is a dropped filter, never an
     injection or a cross-tenant leak.

Output is always a ``QuerySpec`` (or ``None`` when nothing plausible matched).
The resolver does NO authorization and NO SQL — those are the handler's and the
compiler's jobs.
"""
from __future__ import annotations

import json
import re
from typing import List, Optional

from access import attribute_resolver, schema_registry, table_ranker
from access.query_spec import DEFAULT_LIMIT, Filter, MAX_LIMIT, QuerySpec
from access.schema_registry import _singular, _tokenize


_PRONOUNS = {"he", "him", "his", "she", "her", "hers", "it", "its",
             "they", "them", "their", "theirs", "this", "that", "these", "those"}
_STATUS_WORDS = {
    "pending": ("status", "pending"),
    "active": ("active", "1"),
    "inactive": ("active", "0"),
    "approved": ("status", "approved"),
    "rejected": ("status", "rejected"),
    "completed": ("status", "completed"),
}
_AGG_WORDS = re.compile(r"\b(how many|count|number of|total number|total count)\b")
_AVG_WORDS = re.compile(r"\b(average|avg|mean)\b")
_TOP_WORDS = re.compile(r"\b(top|first|latest|newest|recent)\s+(\d+)\b")
_OLDEST = re.compile(r"\b(oldest|earliest)\b")
_NEWEST = re.compile(r"\b(newest|latest|most recent)\b")
_DATA_GATE = re.compile(
    r"\b(show|list|get|give|display|find|fetch|view|how many|count|number of|"
    r"total|who|which|what are|details?|info|information|pending|active|"
    r"inactive|top|all|generate|report)\b"
)
_ATTR_WORDS = {
    "contact", "email", "phone", "mobile", "number", "address", "name",
    "status", "detail", "details", "manager", "owner", "region", "city",
    "state", "gst", "pincode", "joined", "join",
}
_FOLLOWUP_SHAPE = re.compile(
    r"^\s*(what|when|where|who|which|whose|how)\b.*\b("
    + "|".join(sorted(_ATTR_WORDS)) + r")\b"
)


def looks_like_data_question(text: str, registry=None) -> bool:
    """Cheap gate used by app.py's intent fallback. True when the text either
    (a) mentions a known table/synonym AND uses a data verb, or (b) is an
    attribute follow-up ('his contact?', 'when did he join?') that the handler
    can resolve against the active entity in conversation memory. Pure chit-chat
    stays on the existing 'general' path."""
    if not text:
        return False
    low = text.lower()
    try:
        registry = registry or schema_registry.get()
    except Exception:
        return False
    # (a0) Phase-6 exact fast path: the user typed a real table name verbatim
    # ("vehicle_types", "wear_defects_uploads") — always a database query, even
    # with no verb.
    core = "_".join(table_ranker._core_tokens(text))
    if core and registry.has_table(core):
        return True
    # (a) explicit data question naming an entity
    if _DATA_GATE.search(low) and registry.mentions_entity_noun(_content_tokens(text)):
        return True
    # (a2) a concrete attribute value with no entity noun ("serial number X",
    #      "email a@b.com") — the attribute implies the entity. Must hit the DB,
    #      never a free-form LLM answer.
    if attribute_resolver.mentions_attribute_lookup(text):
        return True
    # (b) pronoun/attribute follow-up about the current entity
    has_pron = any(re.search(rf"\b{p}\b", low) for p in _PRONOUNS)
    has_attr = any(re.search(rf"\b{w}\b", low) for w in _ATTR_WORDS)
    if (has_pron and has_attr) or _FOLLOWUP_SHAPE.match(low):
        return not registry.mentions_entity_noun(_content_tokens(text))
    return False


def _content_tokens(text: str) -> List[str]:
    return [t for t in _tokenize(text) if t not in _PRONOUNS]


def names_non_tyre_entity(text: str, registry=None) -> bool:
    """True if the text names a database entity but does NOT literally say
    'tyre'/'tire'. app.py uses this to stop the greedy tyre-lookup regex from
    hijacking 'show engineer 5'/'show branch 2'/'show customer 5' — the legacy
    tyre handler is for EXPLICIT tyre queries only; everything else is deferred
    to the universal engine.

    NOTE: we deliberately do NOT inspect the matched table's name. Many non-tyre
    entities live in tables whose names contain 'tyre' (tyre_dealer_branches,
    customer_cr_tyres); keying off that wrongly kept them on the tyre path."""
    if not text:
        return False
    if re.search(r"\b(tyre|tyres|tire|tires)\b", text.lower()):
        return False                       # explicitly about tyres -> legacy path
    try:
        registry = registry or schema_registry.get()
    except Exception:
        return False
    return registry.mentions_entity_noun(_content_tokens(text))


def _select_table(text: str, registry):
    """Return (table, assumptions). Picks the deterministic top-ranked table;
    states an assumption only when a NON-confident pick had close runners-up of
    the SAME entity (so an exact/alias match never gets a noisy note)."""
    ranked = registry.search_tables(_content_tokens(text), raw=text)
    if not ranked:
        return None, []
    best, best_score = ranked[0]
    assumptions = []
    if best_score < table_ranker.CONFIDENT:
        alts = [t for t, s in ranked[1:4] if s >= best_score - table_ranker.AMBIG_MARGIN]
        if alts:
            assumptions.append(
                f"'{_head_noun(text)}' is ambiguous — showing **{best}** "
                f"(also matched: {', '.join(alts)})."
            )
    return best, assumptions


def _head_noun(text: str, registry=None) -> str:
    """The entity noun the user named (e.g. 'dealer'), NOT a trailing value like
    'E1234567'. Prefers the last token that names a table/synonym."""
    toks = _content_tokens(text)
    try:
        registry = registry or schema_registry.get()
        for tok in reversed(toks):
            if registry.mentions_entity_noun([tok]):
                return tok
    except Exception:
        pass
    alpha = [t for t in toks if t.isalpha()]
    return alpha[-1] if alpha else (toks[-1] if toks else text)


def _place_filter(text: str, table: str, registry) -> Optional[Filter]:
    """Detect 'in <Place>' -> LIKE on a city/state-like column."""
    m = re.search(r"\b(?:in|at|from)\s+([A-Za-z][A-Za-z .]+?)(?:\?|$|\s+(?:with|who|and))",
                  text, re.IGNORECASE)
    if not m:
        return None
    place = m.group(1).strip().strip(".")
    if not place or place.lower() in _STATUS_WORDS:
        return None
    for kind in ("city", "state"):
        col = registry.find_filter_column(table, kind)
        if col:
            return Filter(col, "LIKE", place)
    return None


# A STANDALONE integer: "engineer 5", "dealer 12", "#102" — but NOT a digit
# embedded in a code like "E1234567", "INV-1023" or "RJ14AB1234".
_BARE_ID_RE = re.compile(r"(?:#|\bid\s*[:=]?\s*)?(?<![\w\-/])(\d{1,9})(?![\w\-/])")
# A code-like token (letters AND digits mixed) — a typed identifier, never a PK.
_CODE_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9\-/]*[A-Za-z])(?=[A-Za-z0-9\-/]*\d)"
                            r"[A-Za-z0-9][A-Za-z0-9\-/]{3,}\b")


def _id_after_noun(text: str, table: str, registry) -> Optional[Filter]:
    """A bare integer (engineer 5, dealer 12, branch 3, #102) -> PK = N."""
    if _TOP_WORDS.search(text):
        return None                      # "top 5" is a quantity, not an id
    m = _BARE_ID_RE.search(text)
    if not m:
        return None
    pk = registry.primary_key(table)
    if not pk:
        return None
    return Filter(pk, "=", int(m.group(1)))


def _has_code_token(text: str) -> bool:
    return bool(_CODE_TOKEN_RE.search(text))


def _status_filter(text: str, table: str, registry) -> Optional[Filter]:
    low = text.lower()
    for word, (kind, value) in _STATUS_WORDS.items():
        if re.search(rf"\b{word}\b", low):
            if kind == "active":
                col = registry.find_filter_column(table, "active")
                if col and col == "is_active":
                    return Filter(col, "=", int(value))
                if col:
                    return Filter(col, "LIKE", word)
            else:
                col = registry.find_filter_column(table, "status")
                if col:
                    return Filter(col, "LIKE", word)
    return None


def _is_followup(text: str, registry) -> bool:
    """A pronoun/attribute question with no fresh entity noun."""
    low = text.lower().strip()
    # Naming a real table/synonym means a NEW entity, not a follow-up. (A bare
    # column word like 'contact' does NOT count as naming an entity.)
    if registry.mentions_entity_noun(_content_tokens(text)):
        return False
    if any(re.search(rf"\b{p}\b", low) for p in _PRONOUNS):
        return True
    if _FOLLOWUP_SHAPE.match(low):
        return True
    # Short attribute questions: "contact?", "email"
    return (any(re.search(rf"\b{w}\b", low) for w in _ATTR_WORDS)
            and len(low.split()) <= 4)


# ---------------------------------------------------------------------------
# Requirement-driven planning (Phase 3-6): output fields, relationships, joins.
# ---------------------------------------------------------------------------
# "<X> of|for|about <identifier>" — identifier is "<entity> <id>" or an attribute
# ("serial number ZFYBD89081"). X is a field, a related entity, or a full report.
_REL_RE = re.compile(
    r"^\s*(?:tell|show|give|get|list|find|display|what(?:'?s| is| are)?)?\s*"
    r"(?:me\s+)?(?:the\s+)?(.+?)\s+(?:of|for|about|on)\s+(?:the\s+)?(.+?)\s*$",
    re.I)
_ENT_ID_RE = re.compile(r"^([a-z][a-z_ ]*?)s?\s*#?\s*(\d+)$", re.I)
_REPORT_RE = re.compile(r"\b(complete|everything|entire|full|all\s+(?:the\s+)?details?)\b", re.I)
# "tell/list all <field>(s)" — a projection over the whole (canonical) table.
_PROJ_RE = re.compile(
    r"^\s*(?:tell|show|give|get|list|display)?\s*(?:me\s+)?(?:all|every)\s+(.+?)\s*$",
    re.I)
_FIELD_QUALIFIER = re.compile(r"\b(id|number|no|code|date|name|status|count)$", re.I)
from access.query_spec import Join  # noqa: E402


def _canonical_table(noun: str, registry) -> Optional[str]:
    """The table a business noun denotes, only when confident (exact/alias/
    normalized/synonym) — so 'tyre' -> tyre_details, 'vehicle' -> vehicles."""
    cands = registry.rank_tables(noun)
    if cands and cands[0].score >= table_ranker.W_SYN:
        return cands[0].table
    return None


def _implicit_fk(base: str, ref: str, registry) -> Optional[str]:
    """A column on ``base`` that points at ``ref``'s primary key. Handles both
    the full-name convention (vehicle_id -> vehicles) AND the short-name one
    (brand_id -> tyre_brands, model_id -> tyre_models): a ``<X>_id`` column whose
    entity ``X`` appears as a token of the referenced table name."""
    bmeta = registry.table(base)
    if not bmeta or not registry.primary_key(ref):
        return None
    for cand in (_singular(ref) + "_id", ref + "_id", ref.rstrip("s") + "_id"):
        if cand in bmeta.columns:
            return cand
    ref_tokens = {_singular(t) for t in _tokenize(ref)}
    for col in bmeta.columns:
        if not col.endswith("_id"):
            continue
        prefix = _singular(col[:-3])
        if prefix and prefix in ref_tokens:
            return col
    return None


def _parse_identifier(idphrase: str, registry):
    """Parse the identifier after 'of'. Returns
    (base_table, base_filters, entity_noun, entity_id) or None."""
    em = _ENT_ID_RE.match(idphrase.strip())
    if em:
        enoun, nid = em.group(1).strip(), int(em.group(2))
        btable = _canonical_table(enoun, registry)
        pk = registry.primary_key(btable) if btable else None
        if btable and pk:
            return btable, [Filter(pk, "=", nid)], enoun, nid
    if attribute_resolver.mentions_attribute_lookup(idphrase):
        btable, bf = attribute_resolver.best_table_for_attributes(idphrase)
        if btable and bf:
            return btable, bf, None, None
    # A bare alphanumeric code ("ZFYBD89081") with no attribute word — the
    # dominant identifier in this domain is a serial number.
    code = idphrase.strip()
    if (re.fullmatch(r"[A-Za-z0-9\-/]{4,}", code)
            and re.search(r"[A-Za-z]", code) and re.search(r"\d", code)):
        btable, bf = attribute_resolver.best_table_for_attributes("serial number " + code)
        if btable and bf:
            return btable, bf, None, None
    return None


def _plan_relational(text: str, registry) -> Optional[QuerySpec]:
    m = _REL_RE.match(text.strip())
    if not m:
        return None
    xphrase = re.sub(r"^(?:all|the)\s+", "", m.group(1).strip().lower())
    parsed = _parse_identifier(m.group(2), registry)
    if not parsed:
        return None
    btable, bfilters, enoun, nid = parsed
    bpk = registry.primary_key(btable)

    # --- REPORT: "complete details / everything about ..." -> multi-table ---
    if _REPORT_RE.search(xphrase) or xphrase in ("details", "detail", "info"):
        spec = QuerySpec(table=btable, filters=bfilters, limit=1, shape="lookup")
        spec.report = True
        spec.entity_noun = enoun or btable
        spec.assumptions.append(f"complete report for `{btable}`")
        return spec

    # --- 1. FIELD on the base table (projection): "vehicle id", "serial
    #        number", "avg nsd". A bare entity word ("brand") whose only match is
    #        its *_id column is NOT projected here — it traverses to the entity. ---
    xcol = attribute_resolver.resolve_column(btable, xphrase, strict=True)
    if xcol and (_FIELD_QUALIFIER.search(xphrase) or not xcol.endswith("_id")):
        spec = QuerySpec(table=btable, columns=[xcol], filters=bfilters,
                         limit=1, shape="lookup")
        spec.assumptions.append(f"{xphrase} from `{btable}`")
        return spec

    # --- 2. PARENT traversal via the lead entity token: "<lead>_id" on base.
    #        Covers both a bare entity ("brand"/"vehicle" -> whole parent row)
    #        and entity+attribute ("vehicle number" -> a column on the parent). ---
    xtoks = _content_tokens(xphrase)
    lead = _singular(xtoks[0]) if xtoks else ""
    fk_direct = lead + "_id"
    if lead and registry.has_column(btable, fk_direct):
        target = None
        for c in registry.rank_tables(lead):
            t_tokens = {_singular(t) for t in _tokenize(c.table)}
            if lead in t_tokens and registry.primary_key(c.table) and c.table != btable:
                target = c.table
                break
        if target:
            if len(xtoks) <= 1:                      # bare entity -> whole row
                cols = [f"{target}.*"]
            else:                                    # entity + attribute -> column
                zc = (attribute_resolver.resolve_column(target, xphrase, strict=True)
                      or attribute_resolver.resolve_column(
                          target, " ".join(xtoks[1:]), strict=True))
                cols = [zc] if zc else [f"{target}.*"]
            spec = QuerySpec(table=btable, columns=cols, filters=bfilters,
                             joins=[Join(target, fk_direct,
                                         registry.primary_key(target))],
                             limit=1, shape="lookup")
            spec.assumptions.append(f"{xphrase} of {enoun or btable} (via `{target}`)")
            return spec

    # --- 3. CHILD traversal: a related table holds <entity>_id ("inspection /
    #        claim / defect of tyre 203" -> inspection_details WHERE tyre_id=203). ---
    if enoun:
        xcands = [c.table for c in registry.rank_tables(xphrase)
                  if c.score >= table_ranker.W_ENTITY][:6]
        best = None
        for xtable in xcands:
            if registry.has_column(xtable, enoun + "_id"):
                key = registry.table(xtable).row_estimate
                if best is None or key > best[0]:
                    best = (key, xtable)
        if best:
            xtable = best[1]
            spec = QuerySpec(table=xtable,
                             filters=[Filter(enoun + "_id", "=", nid)], shape="list")
            spec.assumptions.append(f"{xphrase} where `{enoun}_id` = {nid}")
            return spec
    return None


def _plan_projection(text: str, registry) -> Optional[QuerySpec]:
    """'tell all serial numbers' -> SELECT serial_no (projection, not count)."""
    m = _PROJ_RE.match(text.strip())
    if not m:
        return None
    phrase = m.group(1).strip().lower()
    # Only a projection when the phrase is an ATTRIBUTE, not an entity noun
    # ("all engineers" is a list, not a projection).
    if registry.mentions_entity_noun(_content_tokens(phrase)):
        return None
    if not attribute_resolver.mentions_attribute_lookup(phrase) and \
       not attribute_resolver._ROUTE_HINT_RE.search(phrase):
        # also accept a plain attribute word (serial/email/contact...)
        if not any(re.search(rf"\b{w}\b", phrase) for w in _ATTR_WORDS):
            return None
    tbl, col = attribute_resolver.best_table_for_column(phrase.rstrip("s"))
    if not tbl or not col:
        tbl, col = attribute_resolver.best_table_for_column(phrase)
    if not tbl or not col:
        return None
    spec = QuerySpec(table=tbl, columns=[col], shape="list", limit=MAX_LIMIT)
    spec.assumptions.append(f"all `{col}` from `{tbl}`")
    return spec


def has_relational_pattern(text: str) -> bool:
    """For app.py routing: a relational/projection query that must go to the
    planner even if it mentions 'tyre' (so it isn't grabbed by the legacy
    tyre-lookup handler)."""
    if not text:
        return False
    try:
        registry = schema_registry.get()
    except Exception:
        return False
    m = _REL_RE.match(text.strip())
    if m and _parse_identifier(m.group(2), registry):
        return True
    m = _PROJ_RE.match(text.strip())
    if m:
        ph = m.group(1).strip().lower()
        return (not registry.mentions_entity_noun(_content_tokens(ph))
                and (attribute_resolver.mentions_attribute_lookup(ph)
                     or any(re.search(rf"\b{w}\b", ph) for w in _ATTR_WORDS)))
    return False


def alternative_specs(spec: QuerySpec, registry) -> "list[QuerySpec]":
    """Phase 11: ranked FALLBACK execution plans. When a lookup by an attribute
    (e.g. a serial) finds no row on the chosen table, the same identifier may
    live on another table — so we re-target the query at the next-best tables
    that carry that column. Driven by the schema graph, not hardcoded."""
    if spec.report or spec.agg or spec.group_by or spec.joins or spec.needs_clarification:
        return []
    # The identifying '=' filter on a non-primary-key column.
    pk = registry.primary_key(spec.table)
    attr = next((f for f in spec.filters
                 if f.op == "=" and f.col != pk and f.col != "id"), None)
    if attr is None:
        return []
    col = attr.col
    proj = [c for c in spec.columns if c != "*" and not c.endswith(".*")]
    alts = []
    for t, m in registry.tables.items():
        if t == spec.table or col not in m.columns:
            continue
        if re.search(r"(backup|_copy|_\d|z_|_dec|_jan|snapshot|_bak|history)", t):
            continue
        cols = ["*"]
        if proj:
            mapped = [c for c in proj if c in m.columns]
            if len(mapped) != len(proj):
                continue                      # can't satisfy the requested fields
            cols = mapped
        s = QuerySpec(table=t, columns=cols,
                      filters=[Filter(col, "=", attr.val)],
                      limit=spec.limit, shape=spec.shape)
        alts.append((m.row_estimate, s))
    alts.sort(key=lambda x: -x[0])
    return [s for _, s in alts[:3]]


def resolve(user_text: str, user=None, session=None, ai_fn=None) -> Optional[QuerySpec]:
    """Natural language -> QuerySpec (or None)."""
    try:
        registry = schema_registry.get()
    except Exception:
        return None
    if not user_text or not user_text.strip():
        return None

    low = user_text.lower()

    # --- Follow-up: reuse the active entity from conversation memory ---
    if session is not None and _is_followup(user_text, registry):
        table = getattr(session, "active_entity_table", None)
        ent_id = getattr(session, "active_entity_id", None)
        if table and ent_id is not None and registry.has_table(table):
            pk = registry.primary_key(table)
            if pk:
                spec = QuerySpec(table=table, filters=[Filter(pk, "=", ent_id)],
                                 limit=1, shape="lookup")
                spec.assumptions.append(
                    f"Continuing about {table.replace('_', ' ')} #{ent_id}.")
                return spec

    # --- Requirement-driven plans (output field + relationship) FIRST ---
    # "serial number of tyre 203", "vehicle number of tyre 207",
    # "inspection details of tyre 207", "tell all serial numbers".
    rel = _plan_relational(user_text, registry)
    if rel is not None:
        return rel
    proj = _plan_projection(user_text, registry)
    if proj is not None:
        return proj

    # --- Table selection (attribute-aware) ---
    # Strip a trailing grouping clause ("... by manufacturer name") so the GROUP
    # dimension doesn't pull table selection away from the head entity
    # ("count vehicles by manufacturer" must select vehicles, not manufacturers).
    selection_text = _GROUP_RE.sub(" ", user_text)
    table, assumptions = _select_table(selection_text, registry)
    if not table:
        # No entity noun — but an ATTRIBUTE alone implies the entity
        # ("serial number ZFYBD89081" -> the tyre that has that serial).
        if attribute_resolver.mentions_attribute_lookup(user_text):
            cand, _f = attribute_resolver.best_table_for_attributes(user_text)
            if cand:
                table = cand
                assumptions = [f"Matched **{cand}** by the field you gave."]
        if not table:
            return _llm_resolve(user_text, registry, ai_fn)

    # If the user referenced an ATTRIBUTE (serial/email/gst/...), prefer the
    # candidate table that satisfies the MOST attribute phrases. This is what
    # makes "tyre with serial number E1234567" land on tyre_details (which has
    # serial_no) rather than the top name-match.
    ranked = registry.search_tables(_content_tokens(selection_text), raw=selection_text)
    attr_filters = attribute_resolver.extract_filters(
        user_text, table, registry.entity_nouns(table))
    best_n = len(attr_filters)
    for cand, _score in ranked[:6]:
        if cand == table:
            continue
        f = attribute_resolver.extract_filters(
            user_text, cand, registry.entity_nouns(cand))
        if len(f) > best_n:
            assumptions.append(
                f"Using **{cand}** — it has the field(s) you referenced.")
            table, attr_filters, best_n = cand, f, len(f)

    # The attribute already pinned the table, so a generic name-ambiguity note
    # ("also matched ...") would just be noise — drop it.
    if attr_filters:
        assumptions = [a for a in assumptions if "ambiguous" not in a]

    spec = QuerySpec(table=table, assumptions=assumptions)

    # --- Aggregation ---
    # "number of" only counts when it's a quantity ("number of engineers"),
    # NOT when it's part of an attribute name ("serial number of", "invoice
    # number", "vehicle number") — those are fields, never COUNT(*).
    _attr_number = re.search(
        r"\b(serial|invoice|phone|mobile|contact|vehicle|registration|gst|po|"
        r"purchase\s+order|claim|chassis|account|order|part|model|batch|"
        r"reference|reg)\s+number", low)
    if _AGG_WORDS.search(low) and not _attr_number:
        spec.agg = "count"
        spec.shape = "count"
    elif _AVG_WORDS.search(low):
        spec.agg = "avg"
        spec.shape = "aggregate"

    # --- Attribute filters take precedence over a primary-key guess ---
    id_filter = None
    if attr_filters:
        spec.filters.extend(attr_filters)
        # A '=' on a unique/PK column identifies a single record.
        meta = registry.table(table)
        if not spec.agg and any(
            f.op == "=" and meta and meta.is_unique(f.col) for f in attr_filters
        ):
            spec.shape = "lookup"
            spec.limit = 1
        else:
            spec.shape = "list"
    elif attribute_resolver.mentions_attribute_lookup(user_text) or _has_code_token(user_text):
        # The user named an attribute or gave a typed identifier (RFID, a code),
        # but it isn't a real column on this table. Do NOT silently fall back to a
        # primary-key lookup — say the field isn't available instead.
        spec.assumptions.append(
            f"⚠️ That field isn't available on **{table}**, so I couldn't filter "
            "by it. Showing recent records instead — try a field this table has.")
        spec.shape = "list"
    else:
        # No attribute referenced -> a bare integer is a primary-key lookup.
        id_filter = _id_after_noun(user_text, table, registry)
        if id_filter is not None and not spec.agg:
            spec.filters.append(id_filter)
            spec.limit = 1
            spec.shape = "lookup"

    _filtered_cols = {f.col for f in spec.filters}
    place = _place_filter(user_text, table, registry)
    if place is not None and place.col not in _filtered_cols:
        spec.filters.append(place)

    status = _status_filter(user_text, table, registry)
    if status is not None and status.col not in _filtered_cols:
        spec.filters.append(status)

    # --- Grouping: "count engineers BY tp entity", "... per region" ---
    gb = _group_by_column(user_text, table, registry, spec.agg)
    if gb:
        spec.group_by.append(gb)
        if not spec.agg:
            spec.agg, spec.shape = "count", "aggregate"

    # --- Sorting / top-N ---
    mtop = _TOP_WORDS.search(low)
    if mtop:
        spec.limit = max(1, min(int(mtop.group(2)), MAX_LIMIT))
        spec.shape = "list"
    date_col = registry.find_filter_column(table, "date")
    if _OLDEST.search(low) and date_col:
        spec.order_by.append((date_col, "ASC"))
    elif _NEWEST.search(low) and date_col:
        spec.order_by.append((date_col, "DESC"))

    # Default limit for plain "list X" already DEFAULT_LIMIT.
    if spec.shape == "list" and spec.limit == 1 and not id_filter:
        spec.limit = DEFAULT_LIMIT

    # --- Phase 5 Rule 5: never silently choose a LOW-CONFIDENCE table. ---
    # An ATTRIBUTE filter pins the table by a real column, so it's trusted. A
    # bare id ("customer 2") does NOT identify WHICH same-named table is meant,
    # so the deterministic ranker's ambiguity verdict decides whether to ask.
    if not spec.agg and not attr_filters:
        ambiguous, options = table_ranker.is_ambiguous(ranked)
        if ambiguous:
            spec.needs_clarification = True
            spec.candidates = options
    return spec


# A grouping phrase: "by/per <attribute>", or an explicit "group by <attribute>".
_GROUP_RE = re.compile(r"\b(?:group(?:ed)?\s+by|by|per)\s+([a-z][a-z _]+?)"
                       r"(?:\?|$|\s+(?:and|with|where|in))", re.I)


def _group_by_column(text, table, registry, has_agg):
    m = _GROUP_RE.search(text)
    if not m:
        return None
    phrase = m.group(1).strip()
    # Only group when there's a count/aggregate context or an explicit "group by";
    # otherwise "find tyre BY serial" would wrongly be read as grouping.
    if not has_agg and not re.search(r"group(?:ed)?\s+by|\bper\b", text, re.I):
        return None
    col = attribute_resolver.resolve_column(table, phrase)
    if not col:
        col = registry.find_filter_column(table, "status") if "status" in phrase else None
    return col


# ---------------------------------------------------------------------------
# LLM fallback (only when the deterministic path can't pick a table)
# ---------------------------------------------------------------------------
def _llm_resolve(user_text: str, registry, ai_fn) -> Optional[QuerySpec]:
    if ai_fn is None:
        return None
    ranked = registry.search_tables(_content_tokens(user_text), limit=5, raw=user_text)
    candidates = [t for t, _ in ranked] or list(registry.tables)[:5]

    schema_lines = []
    for t in candidates:
        meta = registry.table(t)
        if meta:
            cols = ", ".join(list(meta.columns)[:25])
            schema_lines.append(f"- {t}({cols})")
    schema_block = "\n".join(schema_lines)

    system = (
        "You translate a question into a STRICT JSON query plan. "
        "Use ONLY the table and column names provided. Output ONLY JSON, "
        "no prose, no markdown fences."
    )
    prompt = f"""Available tables and columns:
{schema_block}

JSON schema to return:
{{"table": "<one table from the list>",
  "columns": ["*"],
  "filters": [{{"col": "<column>", "op": "=", "val": <value>}}],
  "agg": null,
  "limit": 25}}

Question: {user_text}

Return ONLY the JSON object."""
    try:
        raw = ai_fn(prompt, system_prompt=system, temperature=0.0)
    except Exception:
        return None

    spec = _parse_json_spec(raw)
    if spec is None:
        # one strict retry
        try:
            raw = ai_fn("OUTPUT ONLY VALID JSON, nothing else.\n" + prompt,
                        system_prompt=system, temperature=0.0)
        except Exception:
            return None
        spec = _parse_json_spec(raw)
    if spec is not None and not registry.has_table(spec.table):
        return None
    return spec


def _parse_json_spec(raw) -> Optional[QuerySpec]:
    if not isinstance(raw, str):
        return None
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    return QuerySpec.from_json(data)
