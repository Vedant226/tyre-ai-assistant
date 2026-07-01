"""
Relationship planner for the Universal Database Intelligence Engine.

This module discovers relationships between tables using only the live schema
metadata (foreign keys, primary keys) from SchemaRegistry. It provides
shortest‑path discovery, join planning, and relationship validation.

All methods are thread‑safe and heavily cached. The module never executes SQL,
never generates SQL, and never detects entities or attributes — it only answers
"how are these tables connected?".
"""

from __future__ import annotations

import json
import logging
import os
from collections import defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple

from access.schema_registry import FK, SchemaRegistry, TableMeta

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RelationshipStep:
    """
    A single join step between two tables.
    """
    source_table: str          # table on the left side of the join
    destination_table: str     # table on the right side
    source_column: str         # column in source_table used in the join
    destination_column: str    # column in destination_table used in the join
    join_type: str = "INNER"   # "INNER" or "LEFT" (default INNER)
    confidence: float = 1.0    # how confident we are this step is correct
    relationship_type: str = "UNKNOWN"  # ONE_TO_ONE, ONE_TO_MANY, MANY_TO_ONE, MANY_TO_MANY

    def __post_init__(self):
        # Confidence must be between 0 and 1
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be between 0 and 1")
        # join_type must be either "INNER" or "LEFT"
        if self.join_type not in ("INNER", "LEFT"):
            raise ValueError("join_type must be 'INNER' or 'LEFT'")
        # relationship_type validation
        valid_rels = {"UNKNOWN", "ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_ONE", "MANY_TO_MANY"}
        if self.relationship_type not in valid_rels:
            raise ValueError(f"Invalid relationship_type: {self.relationship_type}")


@dataclass(frozen=True)
class RelationshipPath:
    """
    A complete relationship path between two tables.
    """
    source_table: str
    destination_table: str
    steps: List[RelationshipStep]   # ordered steps to go from source to dest
    total_hops: int                 # number of steps
    confidence: float               # overall confidence (product of step confidences)
    reasoning: str = ""             # human‑readable explanation


# ---------------------------------------------------------------------------
# Main planner
# ---------------------------------------------------------------------------
class RelationshipPlanner:
    """
    Discover and plan relationships between tables using SchemaRegistry.

    The planner builds an undirected graph from three sources (in priority order):
      1. Business relationships loaded from config/relationships.json
      2. Explicit foreign keys defined in the schema
      3. Inferred relationships based on naming conventions

    It uses BFS with confidence‑tie‑breaking to find the shortest path.
    All discovered paths are cached for performance.
    """

    def __init__(self, schema_registry: SchemaRegistry):
        """
        Args:
            schema_registry: the live SchemaRegistry instance.
        """
        self._registry = schema_registry

        # Fast lookup: set of all columns per table
        self._table_columns: Dict[str, Set[str]] = {
            t: set(meta.columns) for t, meta in self._registry.tables.items()
        }

        # Adjacency built from all relationship sources
        # table -> [(neighbor, RelationshipStep)]
        self._adjacency: Dict[str, List[Tuple[str, RelationshipStep]]] = defaultdict(list)

        # Set of valid steps for quick validation: (src, dst, src_col, dst_col)
        self._valid_steps: Set[Tuple[str, str, str, str]] = set()

        # Store business‑defined relationships for identification
        self._business_edges: Set[Tuple[str, str, str, str]] = set()

        # Build explicit part first (real foreign keys)
        self._build_explicit_edges()

        # Load and incorporate business relationships (highest priority)
        self._load_business_relationships()

        # Infer remaining relationships from naming conventions
        inferred_edges = self._infer_relationships()
        self._build_inferred_edges(inferred_edges)

        logger.info(
            "RelationshipPlanner graph built: %d tables, %d edges (explicit + business), %d inferred",
            len(self._registry.tables),
            sum(1 for v in self._adjacency.values() for _ in v),
            len(inferred_edges),
        )

    # -----------------------------------------------------------------------
    # Graph construction helpers
    # -----------------------------------------------------------------------
    def _build_explicit_edges(self) -> None:
        """Add explicit foreign key relationships to adjacency."""
        for table_name, meta in self._registry.tables.items():
            for fk in meta.fks:
                # Outgoing: table_name -> fk.ref_table
                rel_type_out = self._fk_relationship_type(
                    table_name, fk.ref_table, fk.column, fk.ref_column, forward=True
                )
                step_out = RelationshipStep(
                    source_table=table_name,
                    destination_table=fk.ref_table,
                    source_column=fk.column,
                    destination_column=fk.ref_column,
                    join_type="INNER",
                    confidence=1.0,
                    relationship_type=rel_type_out,
                )
                self._adjacency[table_name].append((fk.ref_table, step_out))
                self._valid_steps.add((table_name, fk.ref_table, fk.column, fk.ref_column))

                # Incoming: fk.ref_table -> table_name (reverse direction)
                rel_type_in = self._fk_relationship_type(
                    fk.ref_table, table_name, fk.ref_column, fk.column, forward=False
                )
                step_in = RelationshipStep(
                    source_table=fk.ref_table,
                    destination_table=table_name,
                    source_column=fk.ref_column,
                    destination_column=fk.column,
                    join_type="INNER",
                    confidence=1.0,
                    relationship_type=rel_type_in,
                )
                self._adjacency[fk.ref_table].append((table_name, step_in))
                self._valid_steps.add((fk.ref_table, table_name, fk.ref_column, fk.column))

        # Ensure every table appears as a key, even if isolated
        for table_name in self._registry.tables:
            if table_name not in self._adjacency:
                self._adjacency[table_name] = []

    def _fk_relationship_type(
        self, from_table: str, to_table: str, from_col: str, to_col: str, forward: bool
    ) -> str:
        """Determine relationship type for a foreign key step."""
        # forward means from referencing side (has the FK) to referenced side
        if forward:
            pk = self._registry.tables[from_table].pk_columns
            if pk == [from_col]:
                return "ONE_TO_ONE"
            return "MANY_TO_ONE"
        else:
            # reverse direction: from referenced to referencing
            pk = self._registry.tables[to_table].pk_columns   # to_table is the referencing one
            if pk == [to_col]:
                return "ONE_TO_ONE"
            return "ONE_TO_MANY"

    # -----------------------------------------------------------------------
    # Business relationships (config/relationships.json)
    # -----------------------------------------------------------------------
    def _load_business_relationships(self) -> None:
        """
        Load and validate business relationships from config/relationships.json.
        Inserts them directly into the graph with confidence = 1.0.
        Missing file or invalid entries are silently ignored.
        """
        config_path = os.path.join(os.getcwd(), "config", "relationships.json")
        if not os.path.isfile(config_path):
            logger.debug("No business relationships file found at %s", config_path)
            return

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            logger.warning("Failed to load business relationships: %s", exc)
            return

        if not isinstance(data, list):
            logger.warning("Business relationships file must contain a JSON array, ignoring.")
            return

        valid_rels = {"UNKNOWN", "ONE_TO_ONE", "ONE_TO_MANY", "MANY_TO_ONE", "MANY_TO_MANY"}
        count_added = 0

        for idx, entry in enumerate(data):
            if not isinstance(entry, dict):
                logger.warning("Business relationship entry %d is not an object, skipping.", idx)
                continue

            src = entry.get("source_table")
            dst = entry.get("destination_table")
            src_col = entry.get("source_column")
            dst_col = entry.get("destination_column")
            if not all(isinstance(x, str) and x for x in (src, dst, src_col, dst_col)):
                logger.warning(
                    "Business relationship entry %d missing required string fields, skipping.", idx
                )
                continue

            # Validate existence of tables and columns
            if src not in self._registry.tables:
                logger.warning(
                    "Business relationship entry %d: source_table '%s' not found, skipping.", idx, src
                )
                continue
            if dst not in self._registry.tables:
                logger.warning(
                    "Business relationship entry %d: destination_table '%s' not found, skipping.", idx, dst
                )
                continue
            if src_col not in self._table_columns[src]:
                logger.warning(
                    "Business relationship entry %d: column '%s' not in table '%s', skipping.",
                    idx, src_col, src
                )
                continue
            if dst_col not in self._table_columns[dst]:
                logger.warning(
                    "Business relationship entry %d: column '%s' not in table '%s', skipping.",
                    idx, dst_col, dst
                )
                continue

            join_type = entry.get("join_type", "INNER").upper()
            if join_type not in ("INNER", "LEFT"):
                logger.warning(
                    "Business relationship entry %d: invalid join_type '%s', defaulting to INNER.",
                    idx, join_type
                )
                join_type = "INNER"

            rel_type = entry.get("relationship_type", "UNKNOWN").upper()
            if rel_type not in valid_rels:
                logger.warning(
                    "Business relationship entry %d: invalid relationship_type '%s', defaulting to UNKNOWN.",
                    idx, rel_type
                )
                rel_type = "UNKNOWN"

            # Avoid duplicating an already‑existing explicit FK (business overrides, but we keep the FK as well)
            # Business relationships are added alongside; if the exact step already exists, skip.
            fwd_tuple = (src, dst, src_col, dst_col)
            rev_tuple = (dst, src, dst_col, src_col)
            if fwd_tuple in self._valid_steps:
                logger.debug(
                    "Business relationship entry %d already covered by an existing edge, skipping.",
                    idx
                )
                continue

            # Forward direction
            step_fwd = RelationshipStep(
                source_table=src,
                destination_table=dst,
                source_column=src_col,
                destination_column=dst_col,
                join_type=join_type,
                confidence=1.0,
                relationship_type=rel_type,
            )
            self._adjacency[src].append((dst, step_fwd))
            self._valid_steps.add(fwd_tuple)
            self._business_edges.add(fwd_tuple)

            # Reverse direction (always add for undirected traversal)
            # Compute reverse relationship type
            rev_rel_type = "UNKNOWN"
            if rel_type == "MANY_TO_ONE":
                rev_rel_type = "ONE_TO_MANY"
            elif rel_type == "ONE_TO_MANY":
                rev_rel_type = "MANY_TO_ONE"
            elif rel_type == "ONE_TO_ONE":
                rev_rel_type = "ONE_TO_ONE"
            elif rel_type == "MANY_TO_MANY":
                rev_rel_type = "MANY_TO_MANY"
            # UNKNOWN stays UNKNOWN

            step_rev = RelationshipStep(
                source_table=dst,
                destination_table=src,
                source_column=dst_col,
                destination_column=src_col,
                join_type=join_type,
                confidence=1.0,
                relationship_type=rev_rel_type,
            )
            self._adjacency[dst].append((src, step_rev))
            self._valid_steps.add(rev_tuple)
            self._business_edges.add(rev_tuple)

            count_added += 1
            logger.info(
                "Added business relationship: %s.%s -> %s.%s (type=%s)",
                src, src_col, dst, dst_col, rel_type
            )

        logger.info("Loaded %d business relationships.", count_added)

    # -----------------------------------------------------------------------
    # Inferred relationships
    # -----------------------------------------------------------------------
    def _infer_relationships(self) -> List[Tuple[str, str, str, str, float, str]]:
        """
        Use naming conventions to guess relationships not covered by explicit FKs
        or business relationships.

        Returns a list of (src_table, dst_table, src_col, dst_col, confidence, forward_type).
        forward_type is the relationship_type when traversing from src to dst.
        """
        tables = self._registry.tables
        table_names = set(tables.keys())
        inferred: List[Tuple[str, str, str, str, float, str]] = []

        # Precompute table name normalised forms for matching
        name_to_table: Dict[str, str] = {}
        for t in table_names:
            name_to_table[t.lower()] = t

        for t_name, meta in tables.items():
            for col in meta.columns:
                # Skip columns already participating in any explicit FK from this table
                if any(fk.column == col for fk in meta.fks):
                    continue
                # Skip columns that are primary keys of this table (usually id)
                if col in meta.pk_columns and len(meta.pk_columns) == 1 and meta.pk_columns[0] == col:
                    continue

                # Rule 1: column ends with "_id"
                if col.endswith("_id"):
                    base = col[:-3].lower()
                    candidates = []
                    if base in name_to_table:
                        candidates.append((name_to_table[base], 0.9))
                    if base + "s" in name_to_table:
                        candidates.append((name_to_table[base + "s"], 0.85))

                    if not candidates:
                        continue

                    target_table_name, base_conf = max(candidates, key=lambda x: x[1])
                    target_pk = tables[target_table_name].pk_columns
                    target_col = target_pk[0] if target_pk else "id"
                    if target_col not in self._table_columns[target_table_name]:
                        continue

                    # Ambiguity penalty
                    conf = base_conf / len(candidates)
                    conf = max(conf, 0.5)

                    # This is MANY_TO_ONE (source column looks like a FK to target)
                    rel_type = "MANY_TO_ONE"
                    inferred.append((t_name, target_table_name, col, target_col, conf, rel_type))
                    continue

        # Second pass: same-named column across different tables (non-id)
        col_to_tables: Dict[str, List[str]] = defaultdict(list)
        for t_name, cols in self._table_columns.items():
            for col in cols:
                if any(fk.column == col for fk in tables[t_name].fks):
                    continue
                col_to_tables[col].append(t_name)

        for col, tbl_list in col_to_tables.items():
            if len(tbl_list) < 2 or col == "id" or col.endswith("_id"):
                continue
            for i in range(len(tbl_list)):
                for j in range(i + 1, len(tbl_list)):
                    t1, t2 = tbl_list[i], tbl_list[j]
                    # Skip if an explicit FK already exists between them in either direction
                    if self._has_explicit_fk(t1, t2, col) or self._has_explicit_fk(t2, t1, col):
                        continue
                    # Skip if a business relationship already covers this pair
                    if ((t1, t2, col, col) in self._valid_steps or
                        (t2, t1, col, col) in self._valid_steps):
                        continue
                    confidence = 0.7 / (len(tbl_list) * 0.5)
                    confidence = max(confidence, 0.4)
                    inferred.append((t1, t2, col, col, confidence, "UNKNOWN"))
                    inferred.append((t2, t1, col, col, confidence, "UNKNOWN"))

        logger.debug("Inferred %d relationships", len(inferred))
        for inf in inferred:
            logger.debug("  %s.%s -> %s.%s (c=%.2f, %s)", inf[0], inf[2], inf[1], inf[3], inf[4], inf[5])
        return inferred

    def _has_explicit_fk(self, src: str, dst: str, col: str) -> bool:
        """Check if there is an explicit FK from src to dst involving the given column."""
        for fk in self._registry.tables[src].fks:
            if fk.ref_table == dst and fk.column == col:
                return True
        return False

    def _build_inferred_edges(self, inferred: List[Tuple[str, str, str, str, float, str]]) -> None:
        """Add inferred relationships to adjacency and valid steps, skipping duplicates."""
        for src, dst, src_col, dst_col, conf, fwd_type in inferred:
            fwd_tuple = (src, dst, src_col, dst_col)
            rev_tuple = (dst, src, dst_col, src_col)

            # Skip if already known (explicit FK or business)
            if fwd_tuple in self._valid_steps or rev_tuple in self._valid_steps:
                continue

            # Forward direction
            step_fwd = RelationshipStep(
                source_table=src,
                destination_table=dst,
                source_column=src_col,
                destination_column=dst_col,
                join_type="LEFT" if conf < 0.8 else "INNER",
                confidence=conf,
                relationship_type=fwd_type,
            )
            self._adjacency[src].append((dst, step_fwd))
            self._valid_steps.add(fwd_tuple)

            # Reverse direction
            rev_type = "UNKNOWN"
            if fwd_type == "MANY_TO_ONE":
                rev_type = "ONE_TO_MANY"
            elif fwd_type == "ONE_TO_MANY":
                rev_type = "MANY_TO_ONE"
            elif fwd_type == "ONE_TO_ONE":
                rev_type = "ONE_TO_ONE"

            step_rev = RelationshipStep(
                source_table=dst,
                destination_table=src,
                source_column=dst_col,
                destination_column=src_col,
                join_type="LEFT" if conf < 0.8 else "INNER",
                confidence=conf,
                relationship_type=rev_type,
            )
            self._adjacency[dst].append((src, step_rev))
            self._valid_steps.add(rev_tuple)

    # -----------------------------------------------------------------------
    # Public API (unchanged signatures)
    # -----------------------------------------------------------------------
    def relationship_exists(self, table1: str, table2: str) -> bool:
        """
        Return True if there is any path between table1 and table2.

        This is a cheap existence check (calls shortest_path and checks if it's not None).
        """
        return self.shortest_path(table1, table2) is not None

    def direct_relationship(self, table1: str, table2: str) -> Optional[RelationshipPath]:
        """
        Return a RelationshipPath if table1 and table2 are directly connected by a foreign key.

        The connection can be in either direction (FK from table1 to table2, or vice versa).
        Returns None if no direct FK exists.
        """
        if table1 == table2:
            return RelationshipPath(
                source_table=table1,
                destination_table=table2,
                steps=[],
                total_hops=0,
                confidence=1.0,
                reasoning="Same table, zero‑hop path."
            )

        # Check all adjacency from table1 to table2 with confidence=1.0 (explicit or business)
        for neighbor, step in self._adjacency.get(table1, []):
            if neighbor == table2 and step.confidence == 1.0:
                return RelationshipPath(
                    source_table=table1,
                    destination_table=table2,
                    steps=[step],
                    total_hops=1,
                    confidence=1.0,
                    reasoning=f"Direct relationship from {table1} to {table2}."
                )
        return None

    def shortest_path(self, table1: str, table2: str) -> Optional[RelationshipPath]:
        """
        Return the shortest relationship path between table1 and table2.

        Uses BFS with confidence‑tie‑breaking. If no path exists,
        returns None. Results are cached.
        """
        return self._shortest_path_cached(table1, table2)

    def find_path(self, table1: str, table2: str) -> Optional[RelationshipPath]:
        """Alias for shortest_path (kept for compatibility)."""
        return self.shortest_path(table1, table2)

    def related_tables(self, table: str) -> Set[str]:
        """
        Return the set of all tables reachable from the given table.

        This includes the table itself. Uses BFS to explore the entire connected
        component.
        """
        if table not in self._registry.tables:
            return set()
        return self._related_tables_cached(table)

    def join_plan(self, path: RelationshipPath) -> List[RelationshipStep]:
        """Return the list of join steps from a RelationshipPath."""
        return path.steps

    def validate_path(self, path: RelationshipPath) -> bool:
        """
        Validate that every step in the path uses existing foreign keys or
        known inferred relationships. Columns must exist.
        """
        for step in path.steps:
            # Basic existence check
            if step.source_table not in self._registry.tables:
                logger.warning("Validation failure: missing source table %s", step.source_table)
                return False
            if step.destination_table not in self._registry.tables:
                logger.warning("Validation failure: missing dest table %s", step.destination_table)
                return False
            if step.source_column not in self._table_columns[step.source_table]:
                logger.warning("Validation failure: column %s.%s missing",
                               step.source_table, step.source_column)
                return False
            if step.destination_column not in self._table_columns[step.destination_table]:
                logger.warning("Validation failure: column %s.%s missing",
                               step.destination_table, step.destination_column)
                return False

            # Check if step is a known allowed join
            if (step.source_table, step.destination_table,
                    step.source_column, step.destination_column) not in self._valid_steps:
                logger.warning(
                    "Validation failure: no relationship from %s.%s to %s.%s",
                    step.source_table, step.source_column,
                    step.destination_table, step.destination_column
                )
                return False

        return True

    def clear_cache(self) -> None:
        """Clear all internal caches."""
        self._shortest_path_cached.cache_clear()
        self._related_tables_cached.cache_clear()

    # -----------------------------------------------------------------------
    # Internal BFS implementation
    # -----------------------------------------------------------------------
    @lru_cache(maxsize=4096)
    def _shortest_path_cached(self, table1: str, table2: str) -> Optional[RelationshipPath]:
        """
        Cached BFS implementation with confidence tie‑breaking.

        Returns the shortest path (minimum hops), and among those the one with
        highest confidence. Returns None if no path exists.
        """
        if table1 not in self._registry.tables or table2 not in self._registry.tables:
            return None

        if table1 == table2:
            return RelationshipPath(
                source_table=table1,
                destination_table=table2,
                steps=[],
                total_hops=0,
                confidence=1.0,
                reasoning="Same table."
            )

        # Best known path to each table: (hops, confidence, predecessor, step)
        best: Dict[str, Tuple[int, float, Optional[str], Optional[RelationshipStep]]] = {}
        best[table1] = (0, 1.0, None, None)

        # Priority queue: (hops, -confidence, table) — min hops, max confidence
        import heapq
        heap = [(0, -1.0, table1)]

        while heap:
            hops, neg_conf, current = heapq.heappop(heap)
            current_conf = -neg_conf

            # Skip outdated entries
            if best[current][0] < hops or (best[current][0] == hops and best[current][1] > current_conf):
                continue

            for neighbor, step in self._adjacency.get(current, []):
                new_hops = hops + 1
                new_conf = current_conf * step.confidence
                if new_conf < 0.01:
                    new_conf = 0.01

                if neighbor not in best or new_hops < best[neighbor][0] or \
                   (new_hops == best[neighbor][0] and new_conf > best[neighbor][1]):
                    best[neighbor] = (new_hops, new_conf, current, step)
                    heapq.heappush(heap, (new_hops, -new_conf, neighbor))

        if table2 not in best:
            return None

        # Reconstruct path
        steps_rev: List[RelationshipStep] = []
        node = table2
        while node != table1:
            _, _, prev, step = best[node]
            steps_rev.append(step)
            node = prev
        steps = list(reversed(steps_rev))

        total_hops = len(steps)
        confidence = 1.0
        for s in steps:
            confidence *= s.confidence
        confidence = max(confidence, 0.01)

        reasoning = f"Shortest path with {total_hops} hop(s), confidence {confidence:.2f}."
        logger.debug("Found path %s -> %s: %s", table1, table2, reasoning)
        return RelationshipPath(
            source_table=table1,
            destination_table=table2,
            steps=steps,
            total_hops=total_hops,
            confidence=confidence,
            reasoning=reasoning
        )

    # -----------------------------------------------------------------------
    # Related tables (connected component)
    # -----------------------------------------------------------------------
    @lru_cache(maxsize=1024)
    def _related_tables_cached(self, table: str) -> Set[str]:
        """Cached BFS to find all tables reachable from `table`."""
        if table not in self._registry.tables:
            return set()

        visited = {table}
        queue = deque([table])

        while queue:
            current = queue.popleft()
            for neighbor, _ in self._adjacency.get(current, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)

        return visited


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------
def get_relationship_planner(schema_registry: Optional[SchemaRegistry] = None) -> RelationshipPlanner:
    """
    Get a RelationshipPlanner instance using the provided (or default) SchemaRegistry.

    Args:
        schema_registry: optional SchemaRegistry instance. If omitted, uses the singleton.

    Returns:
        RelationshipPlanner instance.
    """
    if schema_registry is None:
        from access import schema_registry
        schema_registry = schema_registry.get()
    return RelationshipPlanner(schema_registry)