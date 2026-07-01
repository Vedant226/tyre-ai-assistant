"""Deterministic table-ranking engine (the Database Planner's core).

Replaces the old similarity-first scoring, where a business synonym
(``vehicle`` -> ``vehicles``) outscored an EXACT table name the user typed
(``vehicle_types``). Ranking is now strictly tiered — semantic similarity is the
LAST resort, never able to override an exact, alias, or normalized name match:

    1000  exact table-name match        ("vehicle_types"   -> vehicle_types)
     900  alias / synonym EXACT         ("dealer"          -> tr_dealers)
     850  normalized name match         ("vehicle types"   -> vehicle_types)
     800  synonym phrase contained      ("scrap dealer"    -> scrap_dealers)
     700  entity / token-coverage match ("vehicle"         -> vehicle tables)
     650  column match                  ("serial"          -> tables w/ serial_no)
     100  semantic similarity (fuzzy)   last-resort only

Modifiers (only at tiers < 850, never on a name the user typed literally):
  * canonical preference  +20  (config ``canonical_tables`` — a tie-breaker)
  * explicit-keyword boost +150 (table has a 'history'/'log'/'upload' word that
    the QUERY also contains -> "tyre history" -> tyre_history_log)
  * negative bias         -300 (table has such a word the query did NOT ask for)

The ranker is pure and deterministic: same query + schema -> same ranking, no
LLM. It exposes a score BREAKDOWN so the planner can log exactly why a table won
(Phase 9), and an ``is_ambiguous`` helper so the planner asks instead of guessing.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Tuple

from access import config_loader
from access.schema_registry import _singular

# Tier weights.
W_EXACT, W_ALIAS, W_NORM, W_SYN, W_ENTITY, W_COLUMN = 1000, 900, 850, 800, 700, 650
CANONICAL_BONUS = 20
EXPLICIT_KW_BOOST = 70
DEMOTE_PENALTY = 300

# A table at or above this score is a confident, unambiguous pick.
CONFIDENT = 800
# Two candidates within this margin (and below CONFIDENT) -> ambiguous.
AMBIG_MARGIN = 60

# Generic words stripped before matching a table NAME (verbs / fillers only —
# NOT meaningful suffixes like 'details', 'history', 'uploads').
_FILLER = {
    "show", "list", "get", "give", "display", "fetch", "view", "find", "see",
    "the", "a", "an", "me", "my", "our", "all", "please", "want", "need",
    "of", "for", "to", "with", "data", "record", "records", "info",
    "information", "about", "some", "any", "every",
}


def _norm_tokens(s: str) -> List[str]:
    """Split a name/query into lower tokens, honouring camelCase and any
    separator: 'VehicleTypes' / 'vehicle-types' / 'vehicle_types' -> [vehicle,types]."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s or "")
    return [t for t in re.split(r"[^A-Za-z0-9]+", s.lower()) if t]


def _core_tokens(query: str) -> List[str]:
    toks = [t for t in _norm_tokens(query) if t not in _FILLER]
    while toks and toks[-1].isdigit():        # drop a trailing id ("dealer 7")
        toks.pop()
    return toks


@lru_cache(maxsize=2048)
def _table_forms(name: str):
    toks = _norm_tokens(name)
    sing = [_singular(t) for t in toks]
    return ("_".join(toks), "_".join(sing), frozenset(toks), frozenset(sing))


@lru_cache(maxsize=1)
def _config():
    cfg = config_loader.db_query()
    canon = set((cfg.get("canonical_tables") or {}).values())
    demote = {_singular(k) for k in (cfg.get("demote_keywords") or [])}
    return canon, demote


@dataclass
class Candidate:
    table: str
    score: int
    tier: str
    rows: int = 0
    detail: Dict = field(default_factory=dict)


def _syn_forms(synonyms):
    """Normalized underscore forms + token set for a table's synonyms."""
    us, toks = set(), set()
    for syn in synonyms or ():
        t = _norm_tokens(syn)
        if t:
            us.add("_".join(t))
            us.add("_".join(_singular(x) for x in t))
            toks.update(_singular(x) for x in t)
    return us, toks


def rank(query: str, registry) -> List[Candidate]:
    """Return candidate tables, best-first, with a score breakdown each."""
    core = _core_tokens(query)
    if not core:
        return []
    core_us = "_".join(core)
    core_sing = frozenset(_singular(t) for t in core)
    core_set = frozenset(core)
    canon, demote = _config()

    # 6a. exact-name fast path (Phase 6): user literally typed a table name.
    if registry.has_table(core_us):
        return [Candidate(core_us, W_EXACT, "exact", {"matched": core_us})]

    out: List[Candidate] = []
    for tname, meta in registry.tables.items():
        name_us, name_sing, name_toks, name_sing_toks = _table_forms(tname)
        syn_us, syn_toks = _syn_forms(registry._synonyms.get(tname))

        tier, label = 0, ""
        if core_us == name_us:
            tier, label = W_EXACT, "exact"
        elif core_us in syn_us:
            tier, label = W_ALIAS, "alias"
        elif core_sing == name_sing_toks and len(core_sing) == len(name_sing_toks):
            tier, label = W_NORM, "normalized"
        elif "_".join(_singular(t) for t in core) == name_sing:
            tier, label = W_NORM, "normalized"
        else:
            # synonym phrase contained in the query
            joined = " ".join(core)
            if any(s.replace("_", " ") in joined for s in syn_us if "_" in s or s in core_set):
                tier, label = W_SYN, "synonym"
            else:
                matched = core_sing & (name_sing_toks | syn_toks)
                if matched:
                    tier = W_ENTITY + 25 * len(matched)
                    label = "entity"
                elif any(_col_match(c, meta) for c in core):
                    tier, label = W_COLUMN, "column"
                else:
                    ratio = difflib.SequenceMatcher(None, core_us, name_us).ratio()
                    if ratio >= 0.6:
                        tier, label = int(100 * ratio), "semantic"
        if tier <= 0:
            continue

        score = tier
        detail = {"tier": label, "base": tier}
        # Within the name/synonym tiers, prefer the MORE SPECIFIC table — the one
        # covering more query tokens — so "dealer branches" (covers dealer+branch)
        # beats "dealer" alone. Small bonus: never crosses a tier boundary.
        if label in ("alias", "normalized", "synonym"):
            coverage = len(core_sing & (name_sing_toks | syn_toks))
            score += 8 * coverage
            detail["coverage"] = coverage
        # Modifiers apply ONLY to weak (entity/column/semantic) matches — never
        # to an exact/alias/normalized/synonym match the user effectively named,
        # so e.g. claim_requests (synonym 'pending claim') is never demoted for
        # incidentally containing 'request'.
        if label in ("entity", "column", "semantic"):
            bad_in_name = {kw for kw in demote if kw in name_sing_toks}
            requested = {kw for kw in bad_in_name if kw in core_sing}
            if requested:
                score += EXPLICIT_KW_BOOST
                detail["explicit_kw"] = sorted(requested)
            elif bad_in_name:
                score -= DEMOTE_PENALTY
                detail["demoted"] = sorted(bad_in_name)
            if tname in canon:
                score += CANONICAL_BONUS
                detail["canonical"] = True
        out.append(Candidate(tname, score, label,
                             getattr(meta, "row_estimate", 0), detail))

    # Ties broken deterministically: bigger (more canonical) table, then shorter
    # name — so "tyre history" prefers tyre_history_log over tyre_km_history.
    out.sort(key=lambda c: (-c.score, -c.rows, len(c.table)))
    return out


def _col_match(token: str, meta) -> bool:
    t = _singular(token)
    for col in meta.columns:
        if t in _table_forms(col)[3]:        # singular column tokens
            return True
    return False


def is_ambiguous(ranked: List[Tuple[str, float]]):
    """``ranked`` is [(table, score), ...]. Returns (ambiguous, [tables]).
    Confident (>= CONFIDENT) picks are never ambiguous; otherwise two-plus
    candidates within ``AMBIG_MARGIN`` mean the planner should ask."""
    if not ranked:
        return False, []
    best_t, best_s = ranked[0]
    if best_s >= CONFIDENT:
        return False, []
    close = [t for t, s in ranked if s >= best_s - AMBIG_MARGIN]
    if len(close) >= 2:
        return True, close[:3]
    return False, []
