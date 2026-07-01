"""
Attribute ownership resolver for the Universal Database Intelligence Engine.

This module resolves which table (and column) owns a given business attribute.
It relies entirely on the live SchemaRegistry for schema metadata and uses a
configuration‑driven alias map for business‑to‑physical column name translation.

All methods are thread‑safe and heavily cached. The module never executes SQL,
never generates SQL, and never performs entity detection — it only answers
"which table contains this column?".
"""

from __future__ import annotations

import json
import logging
import difflib
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union, Any

from access import config_loader
from access.schema_registry import SchemaRegistry, TableMeta

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AttributeOwnerResult:
    """Complete ownership information for a single attribute in one table."""
    attribute: str               # original business attribute requested (e.g. "tread depth")
    column: str                  # physical column name (e.g. "avg_nsd")
    table: str                   # owning table name
    datatype: str                # SQL data type from INFORMATION_SCHEMA
    confidence: float            # 0.0 – 1.0, higher is more confident
    is_primary_key: bool
    is_foreign_key: bool
    is_unique: bool
    aliases: List[str] = field(default_factory=list)   # all aliases that resolve to this column
    reasoning: str = ""          # human‑readable explanation of confidence

    def __post_init__(self):
        # Ensure confidence is clamped
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")


# ---------------------------------------------------------------------------
# Configuration loader for attribute aliases
# ---------------------------------------------------------------------------
def _load_aliases() -> Dict[str, List[str]]:
    """
    Load attribute alias mapping from db_query.json.
    Expected structure (inside the JSON):
        "attribute_aliases": {
            "tread depth": ["avg_nsd", "tread_depth"],
            "tyre number": ["serial_no"],
            "tyre serial": ["serial_no"],
            "registration number": ["vehicle_number"],
            "invoice number": ["invoice_no"],
            "purchase price": ["purchase_price"],
            "claim number": ["claim_no"]
        }
    Returns an empty dict if the key is missing or config not found.
    """
    try:
        cfg = config_loader.db_query()
        aliases = cfg.get("attribute_aliases", {})
        # Normalise keys and values to lower-case for case‑insensitive matching
        return {k.lower(): [v.lower() for v in vals] for k, vals in aliases.items()}
    except Exception as e:
        logger.warning("Could not load attribute aliases from config: %s", e)
        return {}


# ---------------------------------------------------------------------------
# Configuration loader for attribute dictionary (composite, derived, etc.)
# ---------------------------------------------------------------------------
def _load_attribute_dictionary() -> Dict[str, Any]:
    """
    Load the full attribute dictionary from config/attribute_dictionary.json.
    Expected structure:
    {
        "composite_attributes": {
            "health": ["avg_nsd", "remaining_life", "inspection_status"],
            "mileage": ["current_km", "previous_km"]
        },
        "derived_attributes": ["mileage", "tyre_age", "remaining_life", "wear_rate"]
    }
    Returns empty dict if file missing or invalid.
    """
    try:
        cfg_path = Path(__file__).parent.parent.parent / "config" / "attribute_dictionary.json"
        if not cfg_path.exists():
            logger.debug("attribute_dictionary.json not found, using empty")
            return {}
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Normalize keys to lowercase
        result = {}
        for key, value in data.items():
            if key == "composite_attributes":
                result["composite_attributes"] = {k.lower(): [v.lower() for v in vals] for k, vals in value.items()}
            elif key == "derived_attributes":
                result["derived_attributes"] = [v.lower() for v in value]
            else:
                result[key] = value
        return result
    except Exception as e:
        logger.warning("Could not load attribute dictionary: %s", e)
        return {}


# ---------------------------------------------------------------------------
# Main resolver class
# ---------------------------------------------------------------------------
class AttributeOwner:
    """
    Resolve ownership of business attributes to database tables and columns.

    Uses a live SchemaRegistry and an optional alias map. All resolution
    methods are cached for performance.

    Thread‑safe because it uses only immutable data and lru_cache, which is
    thread‑safe in CPython.
    """

    # Fuzzy matching threshold (0.0 - 1.0)
    FUZZY_CUTOFF = 0.6

    # Confidence weights
    CONF_WEIGHTS = {
        "exact_alias": 0.95,
        "exact_column": 0.90,
        "alias_match": 0.85,
        "composite": 0.80,
        "fuzzy": 0.60,
        "fallback": 0.50,
    }

    def __init__(self, schema_registry: SchemaRegistry,
                 alias_config: Optional[Dict[str, List[str]]] = None,
                 attribute_dictionary: Optional[Dict[str, Any]] = None):
        """
        Args:
            schema_registry: the live SchemaRegistry instance.
            alias_config: optional dict mapping business term (lowercase)
                to list of physical column names (lowercase). If not provided,
                loaded from config/db_query.json.
            attribute_dictionary: optional dict with composite/derived attribute
                definitions. If not provided, loaded from config/attribute_dictionary.json.
        """
        self._registry = schema_registry
        self._aliases = alias_config if alias_config is not None else _load_aliases()

        # Pre‑compute a reverse mapping: physical column -> list of aliases that map to it
        self._column_to_aliases: Dict[str, List[str]] = {}
        for alias, columns in self._aliases.items():
            for col in columns:
                self._column_to_aliases.setdefault(col, []).append(alias)

        # We also keep a set of all physical column names that are target of any alias
        self._alias_target_columns: Set[str] = set(self._column_to_aliases.keys())

        # Load attribute dictionary (composite, derived, etc.)
        self._attr_dict = attribute_dictionary if attribute_dictionary is not None else _load_attribute_dictionary()
        self._composite_attributes: Dict[str, List[str]] = self._attr_dict.get("composite_attributes", {})
        self._derived_attributes: Set[str] = set(self._attr_dict.get("derived_attributes", []))

        # Build an index of all column names (lowercase) for fuzzy matching
        self._all_column_names: Set[str] = set()
        for meta in self._registry.tables.values():
            self._all_column_names.update(meta.columns.keys())

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def attribute_exists(self, attribute: str) -> bool:
        """
        Return True if any table has a column matching the attribute (after alias expansion).
        """
        cols = self._resolve_column_names(attribute)
        if not cols:
            return False
        for table_meta in self._registry.tables.values():
            for col in cols:
                if col in table_meta.columns:
                    return True
        return False

    def find_all_owners(self, attribute: str) -> List[AttributeOwnerResult]:
        """
        Return a list of all possible owners (table, column) for this attribute.

        The list is ordered by descending confidence.
        """
        # Use cached version
        return list(self._get_all_owners_cached(attribute))

    def find_owner(self, attribute: str) -> Optional[AttributeOwnerResult]:
        """
        Return the single best owner for this attribute, or None if not found.

        If multiple owners exist, the one with the highest confidence is chosen.
        Ties are broken by (in order): primary key > unique > larger row estimate.
        """
        owners = self.find_all_owners(attribute)
        if not owners:
            return None
        return self._pick_best(owners)

    def best_owner(self, attribute: str,
                   context: Optional[Dict[str, Union[str, Set[str]]]] = None) -> Optional[AttributeOwnerResult]:
        """
        Return the best owner for this attribute, using additional semantic context.

        Context keys (all optional):
            primary_entity (str)       – table name of the primary entity
            related_tables (Set[str])  – other tables already selected
            operation (str)            – operation type (e.g. "LOOKUP", "COUNT")

        This method adjusts confidence scores based on context and returns the
        highest‑scoring owner.
        """
        owners = self._get_all_owners_cached(attribute)
        if not owners:
            return None

        if not context:
            return self._pick_best(owners)

        # Adjust confidence with context
        adjusted = []
        primary = context.get("primary_entity")
        related = context.get("related_tables", set())
        for result in owners:
            conf = result.confidence
            reasoning = result.reasoning
            # Boost if owner table is the primary entity
            if primary and result.table == primary:
                conf += 0.20
                reasoning += " | entity boost: primary table"
            # Boost if owner table is in related tables
            elif related and result.table in related:
                conf += 0.10
                reasoning += " | entity boost: related table"
            # If the attribute is a foreign key, and we have a primary entity,
            # check if this FK references the primary entity's table → boost
            if primary and result.is_foreign_key:
                fks = self._registry.fks_from(result.table)
                for fk in fks:
                    if fk.ref_table == primary and fk.column == result.column:
                        conf += 0.15
                        reasoning += " | relationship boost: FK to primary"
                        break
            # Clamp
            conf = min(1.0, conf)
            # Create a new result with updated confidence/reasoning (we must not mutate frozen result)
            adjusted_result = AttributeOwnerResult(
                attribute=result.attribute,
                column=result.column,
                table=result.table,
                datatype=result.datatype,
                confidence=conf,
                is_primary_key=result.is_primary_key,
                is_foreign_key=result.is_foreign_key,
                is_unique=result.is_unique,
                aliases=result.aliases,
                reasoning=reasoning
            )
            adjusted.append(adjusted_result)

        # Sort by adjusted confidence descending, then by tie‑breakers
        adjusted.sort(key=lambda r: (-r.confidence, self._tie_breaker(r)))
        return adjusted[0] if adjusted else None

    def resolve_attributes(self, attributes: List[str]) -> Dict[str, Optional[AttributeOwnerResult]]:
        """
        Batch resolve multiple attributes.

        Returns a dict mapping each attribute to its best owner (or None if not found).
        """
        return {attr: self.find_owner(attr) for attr in attributes}

    def attribute_metadata(self, attribute: str,
                           table: Optional[str] = None) -> Union[Dict[str, Dict], None]:
        """
        Return detailed metadata for the attribute in a specific table (or all tables).

        Args:
            attribute: business attribute name.
            table: optional table name. If provided, returns metadata for that table only.
                   If omitted, returns a dict keyed by table name with metadata.

        Returns:
            If table is given and attribute exists in that table:
                {
                    "column": str,
                    "datatype": str,
                    "is_primary_key": bool,
                    "is_foreign_key": bool,
                    "is_unique": bool,
                    "aliases": List[str],
                    "is_derived": bool,
                    "is_composite": bool
                }
            If table is omitted, returns {table_name: metadata_dict, ...} for all owners.
            If attribute not found, returns None.
        """
        cols = self._resolve_column_names(attribute)
        if not cols:
            return None

        result = {}
        for table_name, meta in self._registry.tables.items():
            if table and table_name != table:
                continue
            for col in cols:
                if col in meta.columns:
                    metadata = {
                        "column": col,
                        "datatype": meta.columns[col],
                        "is_primary_key": col in meta.pk,
                        "is_foreign_key": any(fk.column == col for fk in meta.fks),
                        "is_unique": col in meta.unique_cols or col in meta.pk,
                        "aliases": self._column_to_aliases.get(col, []),
                        "is_derived": attribute.lower() in self._derived_attributes,
                        "is_composite": attribute.lower() in self._composite_attributes,
                    }
                    if table:
                        return metadata
                    result[table_name] = metadata

        if table:
            return None
        return result if result else None

    def clear_cache(self) -> None:
        """Clear all internal caches."""
        self._get_all_owners_cached.cache_clear()
        self._resolve_column_names.cache_clear()
        self._fuzzy_match_columns.cache_clear()

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------
    @lru_cache(maxsize=1024)
    def _resolve_column_names(self, attribute: str) -> Tuple[str, ...]:
        """
        Resolve a business attribute to a set of physical column names.

        Returns a tuple of column names (lowercase). The result is cached.
        """
        attr_lower = attribute.lower().strip()

        # 1. Check composite attributes first
        if attr_lower in self._composite_attributes:
            return tuple(self._composite_attributes[attr_lower])

        # 2. Check aliases
        if attr_lower in self._aliases:
            return tuple(self._aliases[attr_lower])

        # 3. Check if it's an exact column name (fallback)
        # We'll return the attribute itself; the caller will check existence.
        return (attr_lower,)

    @lru_cache(maxsize=1024)
    def _fuzzy_match_columns(self, attribute: str) -> Dict[str, float]:
        """
        Return a dictionary of column names (lowercase) and their fuzzy similarity scores
        for the given attribute. Only columns with similarity >= FUZZY_CUTOFF are returned.
        Results are cached.
        """
        attr_lower = attribute.lower().strip()
        # If the attribute is already in aliases or composite, we don't need fuzzy
        if attr_lower in self._aliases or attr_lower in self._composite_attributes:
            return {}

        # Use difflib.get_close_matches on all column names
        matches = difflib.get_close_matches(attr_lower, self._all_column_names,
                                            n=20, cutoff=self.FUZZY_CUTOFF)
        # Compute scores
        scores = {}
        for col in matches:
            # Compute a similarity ratio
            ratio = difflib.SequenceMatcher(None, attr_lower, col).ratio()
            if ratio >= self.FUZZY_CUTOFF:
                scores[col] = ratio
        return scores

    @lru_cache(maxsize=1024)
    def _get_all_owners_cached(self, attribute: str) -> Tuple[AttributeOwnerResult, ...]:
        """
        Compute and cache all owners for a given attribute.
        Returns a tuple sorted by confidence descending.
        """
        # Get exact/alias/composite columns
        exact_cols = set(self._resolve_column_names(attribute))

        # Get fuzzy columns (if any)
        fuzzy_cols = self._fuzzy_match_columns(attribute)

        # Combine columns
        columns_seen = set()
        results = []

        # Process exact columns first (higher priority)
        for col in exact_cols:
            columns_seen.add(col)
            for table_name, meta in self._registry.tables.items():
                if col in meta.columns:
                    # Determine match type
                    match_type = "exact_alias" if attribute.lower() == col else "alias_match"
                    if attribute.lower() in self._composite_attributes:
                        match_type = "composite"
                    conf = self._compute_confidence(attribute, col, meta, table_name,
                                                    match_type=match_type,
                                                    fuzzy_score=0.0)
                    result = self._build_result(attribute, col, meta, table_name, conf, match_type)
                    results.append(result)

        # Process fuzzy columns (lower confidence)
        for col, score in fuzzy_cols.items():
            if col in columns_seen:
                continue
            columns_seen.add(col)
            for table_name, meta in self._registry.tables.items():
                if col in meta.columns:
                    conf = self._compute_confidence(attribute, col, meta, table_name,
                                                    match_type="fuzzy",
                                                    fuzzy_score=score)
                    result = self._build_result(attribute, col, meta, table_name, conf, "fuzzy", fuzzy_score=score)
                    results.append(result)

        # Sort by confidence descending
        results.sort(key=lambda r: (-r.confidence, self._tie_breaker(r)))
        return tuple(results)

    def _compute_confidence(self, attribute: str, column: str,
                            meta: TableMeta, table_name: str,
                            match_type: str = "fallback",
                            fuzzy_score: float = 0.0) -> float:
        """
        Compute a weighted confidence score for an owner.
        """
        base = self.CONF_WEIGHTS.get(match_type, self.CONF_WEIGHTS["fallback"])
        # If fuzzy, use base + (1-base)*fuzzy_score
        if match_type == "fuzzy":
            base = self.CONF_WEIGHTS["fuzzy"] + (1 - self.CONF_WEIGHTS["fuzzy"]) * fuzzy_score

        # Boosts
        boost = 0.0
        col_lower = column.lower()
        if col_lower in meta.pk:
            boost += 0.10
        elif col_lower in meta.unique_cols:
            boost += 0.05

        # Canonical table signal (row estimate)
        if meta.row_estimate > 10000:
            boost += 0.03
        elif meta.row_estimate > 1000:
            boost += 0.01

        # Cap
        conf = min(1.0, base + boost)
        return conf

    def _build_result(self, attribute: str, column: str,
                      meta: TableMeta, table_name: str,
                      confidence: float, match_type: str,
                      fuzzy_score: float = 0.0) -> AttributeOwnerResult:
        """
        Build an AttributeOwnerResult with appropriate reasoning.
        """
        aliases = self._column_to_aliases.get(column, [])
        reasoning = self._build_reasoning(attribute, column, meta, confidence,
                                          match_type, fuzzy_score)
        return AttributeOwnerResult(
            attribute=attribute,
            column=column,
            table=table_name,
            datatype=meta.columns[column],
            confidence=confidence,
            is_primary_key=column in meta.pk,
            is_foreign_key=any(fk.column == column for fk in meta.fks),
            is_unique=column in meta.unique_cols or column in meta.pk,
            aliases=aliases,
            reasoning=reasoning
        )

    def _build_reasoning(self, attribute: str, column: str,
                         meta: TableMeta, confidence: float,
                         match_type: str, fuzzy_score: float = 0.0) -> str:
        """Generate a human‑readable explanation of the confidence score."""
        reasons = []
        attr_lower = attribute.lower().strip()
        col_lower = column.lower()

        if match_type == "exact_alias":
            reasons.append("exact alias match")
        elif match_type == "alias_match":
            reasons.append(f"alias mapping: '{attribute}' → '{column}'")
        elif match_type == "composite":
            reasons.append(f"composite attribute: '{attribute}' → '{column}'")
        elif match_type == "fuzzy":
            reasons.append(f"fuzzy match (score={fuzzy_score:.2f})")
        else:
            reasons.append("fallback match")

        if col_lower in meta.pk:
            reasons.append("primary key")
        elif col_lower in meta.unique_cols:
            reasons.append("unique constraint")
        if meta.row_estimate > 10000:
            reasons.append("canonical table (large row count)")

        reason_str = f"confidence={confidence:.2f} (" + ", ".join(reasons) + ")"
        return reason_str

    def _tie_breaker(self, result: AttributeOwnerResult) -> Tuple[int, int, int]:
        """
        Return a tuple for sorting ties: primary key first, then unique, then row_estimate desc.
        """
        meta = self._registry.table(result.table)
        row_est = meta.row_estimate if meta else 0
        return (1 if result.is_primary_key else 0,
                1 if result.is_unique else 0,
                -row_est)   # larger row estimate first

    def _pick_best(self, owners: List[AttributeOwnerResult]) -> Optional[AttributeOwnerResult]:
        """Pick the best owner from a list already sorted by confidence."""
        if not owners:
            return None
        # Use max with tie‑breaker
        best = max(owners, key=lambda r: (r.confidence, self._tie_breaker(r)))
        return best


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------
def get_attribute_owner(schema_registry: Optional[SchemaRegistry] = None,
                        alias_config: Optional[Dict[str, List[str]]] = None) -> AttributeOwner:
    """
    Get an AttributeOwner instance, optionally using a provided SchemaRegistry.

    If no registry is passed, the default singleton is used.
    """
    if schema_registry is None:
        from access import schema_registry
        schema_registry = schema_registry.get()
    return AttributeOwner(schema_registry, alias_config)