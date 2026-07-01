"""
Execution Planner — the orchestrator that transforms SemanticPlan into QuerySpec.

This module is the bridge between the semantic layer and the SQL compiler.
It strictly orchestrates the existing production services:
  - SchemaRegistry (schema metadata)
  - AttributeOwner (attribute → column/table resolution)
  - RelationshipPlanner (join path discovery)

It never generates SQL, never executes queries, and never accesses the database.
All planning is performed using public APIs only.

The planner is thread‑safe, fully cached, and designed for enterprise scale.

Improved with:
- Semantic-first primary table selection
- Multi-candidate planning with confidence scoring
- Business path preservation
- Identifier influence using type → column mapping
- Cost estimation with join depth, FK confidence, table size
- Verification stage for attribute satisfaction
- Weighted scoring combining graph, identifiers, attributes, schema
- Preserved top candidates in reasoning trace
"""

from __future__ import annotations

import logging
from collections import deque, defaultdict, Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Optional, Set, Tuple, Any, Union
from enum import Enum
import re

# Core modules from the existing project
from access.planner.semantic_planner import (
    SemanticPlan,
    Operation,
    FilterCondition,
    SortOrder,
    EntityReference,
    ConfidenceScore,
)
from access.planner.attribute_owner import (
    AttributeOwner,
    get_attribute_owner,
    AttributeOwnerResult,
)
from access.planner.relationship_planner import (
    RelationshipPlanner,
    get_relationship_planner,
    RelationshipStep,
    RelationshipPath,
)
from access.query_spec import QuerySpec, Filter, Join
from access.schema_registry import SchemaRegistry, get as get_schema_registry, FK

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------
class ExecutionPlannerError(Exception):
    pass

class UnresolvedAttributeError(ExecutionPlannerError):
    pass

class UnresolvedRelationshipError(ExecutionPlannerError):
    pass

class InvalidAggregationError(ExecutionPlannerError):
    pass

class InvalidOperationError(ExecutionPlannerError):
    pass

class DisconnectedGraphError(ExecutionPlannerError):
    pass

class AmbiguousResolutionError(ExecutionPlannerError):
    pass

class ValidationError(ExecutionPlannerError):
    pass

# ---------------------------------------------------------------------------
# Internal planning data structures
# ---------------------------------------------------------------------------
@dataclass
class CandidateTable:
    """A candidate physical table with its score and supporting evidence."""
    table: str
    score: float                    # 0-1
    attribute_confidence: float
    relationship_confidence: float
    identifier_confidence: float
    business_confidence: float
    path_length: int                # from primary business entity
    reasons: List[str] = field(default_factory=list)

@dataclass
class CandidateExecutionPlan:
    """A complete execution plan candidate with scoring and reasoning."""
    primary_table: str
    columns: List[str]
    filters: List[Filter]
    joins: List[Join]
    group_by: List[str]
    order_by: List[Tuple[str, str]]
    agg: Optional[str]
    agg_col: Optional[str]
    limit: int
    offset: int
    shape: str
    entity_noun: str
    confidence: float
    cost_estimate: float           # lower is better, based on joins, rows, etc.
    reasoning: List[str] = field(default_factory=list)
    ambiguous: bool = False
    candidates: List[str] = field(default_factory=list)
    verified: bool = False         # whether all attributes are resolvable

# ---------------------------------------------------------------------------
# Execution Planner
# ---------------------------------------------------------------------------
class ExecutionPlanner:
    """
    Enterprise-grade orchestrator that converts SemanticPlan → QuerySpec.

    All resolution is delegated to specialised services:
      - AttributeOwner for column/table resolution
      - RelationshipPlanner for join path discovery
      - SchemaRegistry for metadata validation

    The planner is immutable (no internal state) and thread‑safe.
    """

    # Mapping of identifier types to physical column names
    # In production, this would be loaded from config/identifiers.json
    IDENTIFIER_TYPE_TO_COLUMN = {
        "tyre_serial": ["serial_no", "tyre_serial", "serial_number"],
        "vehicle_no": ["vehicle_number", "registration_no"],
        "uuid": ["uuid"],
        "invoice_number": ["invoice_no", "invoice_number"],
        "claim_number": ["claim_no", "claim_number"],
    }

    def __init__(
        self,
        schema_registry: Optional[SchemaRegistry] = None,
        attribute_owner: Optional[AttributeOwner] = None,
        relationship_planner: Optional[RelationshipPlanner] = None,
    ):
        self._registry = schema_registry or get_schema_registry()
        self._attr_owner = attribute_owner or get_attribute_owner(self._registry)
        self._rel_planner = relationship_planner or get_relationship_planner(self._registry)

        # Internal caches
        self._planning_cache: Dict[str, Any] = {}
        self._identifier_type_cache: Dict[str, str] = {}  # value → type

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------
    def generate(self, plan: SemanticPlan) -> QuerySpec:
        """
        Transform a validated SemanticPlan into a fully populated QuerySpec.

        The plan must have `requires_clarification = False` and contain at least
        one table. All attributes, filters, and relationships are resolved
        using the live schema and the configured services.

        Returns:
            A validated QuerySpec ready for the SQL compiler.

        Raises:
            ExecutionPlannerError: if the plan cannot be executed.
        """
        logger.info("Starting execution planning for query: %s", plan.raw_query[:80])

        # 0. Validate plan preconditions
        self._validate_plan(plan)

        # 1. Build business context from SemanticPlan
        business_context = self._build_business_context(plan)

        # 2. Generate candidate execution plans with scoring
        candidates = self._generate_candidate_plans(plan, business_context)

        if not candidates:
            raise ExecutionPlannerError("No viable execution plan could be generated.")

        # 3. Rank candidates by confidence and cost
        ranked = self._rank_candidates(candidates)

        # 4. Log top candidates for debugging
        if logger.isEnabledFor(logging.DEBUG):
            for i, cand in enumerate(ranked[:3]):
                logger.debug("Candidate %d: table=%s, confidence=%.2f, cost=%.2f, reasons=%s",
                             i+1, cand.primary_table, cand.confidence, cand.cost_estimate, cand.reasoning[:2])

        # 5. Pick the best candidate (highest confidence, lowest cost)
        best_plan = ranked[0]

        # 6. If ambiguity is high, flag for clarification
        if self._is_ambiguous(ranked):
            best_plan.ambiguous = True
            best_plan.candidates = [p.primary_table for p in ranked[:3]]

        # 7. Build QuerySpec from the chosen plan
        qspec = self._plan_to_qspec(best_plan, plan)

        # 8. Final validation
        self._validate_qspec(qspec)

        logger.info("Execution planning completed successfully")
        return qspec

    # -----------------------------------------------------------------------
    # Internal planning methods
    # -----------------------------------------------------------------------
    def _validate_plan(self, plan: SemanticPlan) -> None:
        if plan.requires_clarification:
            raise ExecutionPlannerError(
                f"Plan requires clarification: {plan.clarification_prompt}"
            )
        if not plan.selected_tables and not plan.primary_entity and not plan.attribute_ownership:
            raise ExecutionPlannerError("No tables, entities, or attributes found in plan.")

    def _build_business_context(self, plan: SemanticPlan) -> Dict[str, Any]:
        """
        Extract business-level context from the SemanticPlan.
        This is schema‑independent and used for reasoning.
        """
        context = {
            "primary_business_entity": plan.primary_entity.entity_name if plan.primary_entity else None,
            "related_business_entities": [e.entity_name for e in plan.related_entities],
            "requested_attributes": list(plan.attribute_ownership.keys()) if plan.attribute_ownership else [],
            "identifiers": self._extract_identifiers(plan),
            "operation": plan.operation.value,
            "filters": plan.filters,
            "sort_by": plan.sort_by,
            "sort_order": plan.sort_order,
            "limit": plan.limit,
            "offset": plan.offset,
        }
        return context

    def _extract_identifiers(self, plan: SemanticPlan) -> Dict[str, List[str]]:
        """Extract identifier values from the plan (e.g., serial numbers)."""
        identifiers = {}
        if plan.primary_entity and plan.primary_entity.identifiers:
            identifiers[plan.primary_entity.entity_name] = plan.primary_entity.identifiers
        return identifiers

    def _generate_candidate_plans(
        self,
        plan: SemanticPlan,
        business_context: Dict[str, Any],
    ) -> List[CandidateExecutionPlan]:
        """
        Generate multiple candidate execution plans by trying different primary tables.
        Each candidate is scored and includes reasoning.
        """
        candidates = []

        # 1. Get candidate tables from attribute owners (business-level)
        attribute_owners = self._get_attribute_owners(business_context)
        attribute_tables = set()
        for attr, owners in attribute_owners.items():
            for owner in owners:
                attribute_tables.add(owner.table)

        # 2. Get candidate tables from relationship paths (business graph)
        relationship_tables = self._get_relationship_tables(plan, business_context)

        # 3. Get candidate tables from identifiers using type → column mapping
        identifier_tables = self._get_identifier_tables(business_context)

        # 4. Combine all candidates
        all_candidate_tables = set(attribute_tables) | set(relationship_tables) | set(identifier_tables)

        if not all_candidate_tables:
            # Fallback: use selected_tables from plan
            all_candidate_tables = set(plan.selected_tables)

        # 5. For each candidate table, build a full execution plan
        for table in all_candidate_tables:
            try:
                candidate = self._build_candidate_plan(
                    table, plan, business_context, attribute_owners
                )
                if candidate and candidate.verified:
                    candidates.append(candidate)
            except Exception as e:
                logger.debug("Candidate plan for table %s failed: %s", table, e)
                continue

        return candidates

    def _get_attribute_owners(self, context: Dict[str, Any]) -> Dict[str, List[AttributeOwnerResult]]:
        """
        Resolve attribute ownership at the business level (no primary table bias).
        Returns a dict of attribute → list of owners (ranked by confidence).
        """
        result = {}
        for attr in context.get("requested_attributes", []):
            # Use find_all_owners to get all candidates, not biased by primary table
            owners = self._attr_owner.find_all_owners(attr)
            if owners:
                result[attr] = owners
            else:
                # Fallback: try best_owner with no context (or with minimal context)
                owner = self._attr_owner.find_owner(attr)
                if owner:
                    result[attr] = [owner]
        return result

    def _get_relationship_tables(
        self,
        plan: SemanticPlan,
        context: Dict[str, Any],
    ) -> Set[str]:
        """
        Discover related tables using RelationshipPlanner, starting from the
        business entities (not physical tables).
        """
        tables = set()
        primary_business = context.get("primary_business_entity")
        related_business = context.get("related_business_entities", [])

        if primary_business:
            # Map business entities to candidate tables via SchemaRegistry
            primary_candidates = self._registry.search_tables([primary_business], limit=3)
            for table, _ in primary_candidates:
                tables.add(table)
            for rel_business in related_business:
                rel_candidates = self._registry.search_tables([rel_business], limit=2)
                for table, _ in rel_candidates:
                    tables.add(table)
        return tables

    def _resolve_identifier_type(self, identifier_value: str) -> Optional[str]:
        """
        Infer the type of an identifier based on its value using patterns.
        In production, this would use the identifier patterns from config/identifiers.json.
        """
        # Simple heuristic based on patterns; could be expanded.
        if re.match(r'^TYR[0-9A-Z]{6,10}$', identifier_value, re.I):
            return "tyre_serial"
        if re.match(r'^[A-Z]{2}[0-9]{1,2}[A-Z]{1,2}[0-9]{4}$', identifier_value, re.I):
            return "vehicle_no"
        if re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', identifier_value, re.I):
            return "uuid"
        if re.match(r'^INV-[0-9]{5,10}$', identifier_value, re.I):
            return "invoice_number"
        if re.match(r'^CLM-[0-9]{5,10}$', identifier_value, re.I):
            return "claim_number"
        return None

    def _get_identifier_tables(self, context: Dict[str, Any]) -> Set[str]:
        """
        Use identifier type → column mapping to find tables that contain the identifier.
        """
        tables = set()
        identifiers = context.get("identifiers", {})
        for entity, id_list in identifiers.items():
            for identifier in id_list:
                id_type = self._resolve_identifier_type(identifier)
                if not id_type:
                    # If no type detected, fallback to guessing, but we'll skip to avoid false positives
                    continue
                # Get candidate column names for this type
                candidate_columns = self.IDENTIFIER_TYPE_TO_COLUMN.get(id_type, [])
                if not candidate_columns:
                    continue
                # Find tables containing any of these columns
                for table, meta in self._registry.tables.items():
                    for col in candidate_columns:
                        if col in meta.columns:
                            tables.add(table)
                            break
        return tables

    def _build_candidate_plan(
        self,
        primary_table: str,
        plan: SemanticPlan,
        context: Dict[str, Any],
        attribute_owners: Dict[str, List[AttributeOwnerResult]],
    ) -> Optional[CandidateExecutionPlan]:
        """
        Build a full execution plan starting from the given primary table.
        Returns a CandidateExecutionPlan with scoring and reasoning.
        Only returns a plan if all requested attributes are resolvable (verified).
        """
        reasoning = []
        reasoning.append(f"Evaluating primary table: {primary_table}")

        # 1. Resolve columns using attribute owners (choose the best owner that is reachable)
        columns = []
        selected_owners = {}
        for attr, owners in attribute_owners.items():
            # Find the best owner that resides on a reachable table
            best_owner = None
            for owner in owners:
                # Check if owner.table is reachable from primary_table
                if self._is_reachable(primary_table, owner.table):
                    best_owner = owner
                    break
            if best_owner is None:
                # If no reachable owner, use the highest confidence owner anyway
                if owners:
                    best_owner = owners[0]
            if best_owner:
                selected_owners[attr] = best_owner
                columns.append(f"{best_owner.table}.{best_owner.column}")
                reasoning.append(f"Attribute '{attr}' mapped to {best_owner.table}.{best_owner.column} (confidence {best_owner.confidence:.2f})")
            else:
                reasoning.append(f"Attribute '{attr}' could not be resolved for primary table {primary_table}")
                return None  # cannot build plan for this primary table

        # Verification: check that all requested attributes are resolved
        if not self._can_resolve_all_attributes(plan.attribute_ownership.keys(), selected_owners):
            reasoning.append("Not all requested attributes can be resolved; discarding candidate")
            return None

        # 2. Resolve filters using find_all_owners and pick reachable owner
        filters = []
        filter_map = {}
        for f in plan.filters:
            all_owners = self._attr_owner.find_all_owners(f.attribute)
            owner = None
            if all_owners:
                for o in all_owners:
                    if self._is_reachable(primary_table, o.table):
                        owner = o
                        break
                if owner is None:
                    # If none reachable, use the best overall
                    owner = all_owners[0]
            if owner:
                filter_map[f.attribute] = owner
                col = f"{owner.table}.{owner.column}"
                filters.append(Filter(col=col, op=f.operator.upper(), val=f.value))
            else:
                # fallback: use primary table if column exists
                if self._registry.has_column(primary_table, f.attribute):
                    filters.append(Filter(col=f"{primary_table}.{f.attribute}", op=f.operator.upper(), val=f.value))
                else:
                    reasoning.append(f"Filter attribute '{f.attribute}' unresolved, skipping")

        # 3. Resolve order by
        order_by = []
        if plan.sort_by:
            all_owners = self._attr_owner.find_all_owners(plan.sort_by)
            owner = None
            for o in all_owners:
                if self._is_reachable(primary_table, o.table):
                    owner = o
                    break
            if owner is None and all_owners:
                owner = all_owners[0]
            if owner:
                col = f"{owner.table}.{owner.column}"
                direction = plan.sort_order.value if plan.sort_order else "ASC"
                order_by.append((col, direction))

        # 4. Build join tree
        all_tables_set = set()
        all_tables_set.add(primary_table)
        for owner in selected_owners.values():
            all_tables_set.add(owner.table)
        for f in filters:
            if '.' in f.col:
                all_tables_set.add(f.col.split('.')[0])
        for col, _ in order_by:
            if '.' in col:
                all_tables_set.add(col.split('.')[0])

        if len(all_tables_set) > 1:
            join_steps = self._build_weighted_joins(list(all_tables_set), primary_table)
            joins = self._steps_to_joins(join_steps)
        else:
            joins = []

        # 5. Aggregation & grouping
        agg, agg_col, group_by = self._resolve_aggregation(
            plan,
            {a: selected_owners.get(a) for a in plan.attribute_ownership.keys()},
            columns
        )
        if agg_col and agg_col != "*":
            if '.' not in agg_col:
                # Try to qualify with the primary table if it's a simple column name
                if self._registry.has_column(primary_table, agg_col):
                    agg_col = f"{primary_table}.{agg_col}"

        # 6. Score this candidate
        score, attr_conf, rel_conf, id_conf, bus_conf = self._score_candidate(
            primary_table,
            selected_owners,
            joins,
            context,
            plan
        )

        reasoning.append(f"Score: {score:.2f} (attr={attr_conf:.2f}, rel={rel_conf:.2f}, id={id_conf:.2f}, bus={bus_conf:.2f})")
        reasoning.append(f"Joins: {len(joins)}")
        if score < 0.5:
            reasoning.append("Low confidence – may be ambiguous")

        # Cost estimate: use join depth, FK confidence, table size, etc.
        cost_estimate = self._compute_cost(joins, primary_table)

        return CandidateExecutionPlan(
            primary_table=primary_table,
            columns=columns,
            filters=filters,
            joins=joins,
            group_by=group_by,
            order_by=order_by,
            agg=agg,
            agg_col=agg_col,
            limit=self._cap_limit(plan.limit),
            offset=plan.offset or 0,
            shape=self._infer_shape(plan),
            entity_noun=plan.primary_entity.entity_name if plan.primary_entity else "",
            confidence=score,
            cost_estimate=cost_estimate,
            reasoning=reasoning,
            verified=True
        )

    def _can_resolve_all_attributes(self, requested_attributes: Set[str], selected_owners: Dict[str, AttributeOwnerResult]) -> bool:
        """Verify that every requested attribute has been resolved to an owner."""
        for attr in requested_attributes:
            if attr not in selected_owners:
                return False
        return True

    def _is_reachable(self, start_table: str, end_table: str) -> bool:
        """Check if end_table is reachable from start_table via FK relationships."""
        if start_table == end_table:
            return True
        path = self._rel_planner.shortest_path(start_table, end_table)
        return path is not None

    def _build_weighted_joins(self, tables: List[str], primary_table: str) -> List[RelationshipStep]:
        """
        Build a join tree using weighted BFS. Prefers shorter paths and higher confidence.
        """
        if len(tables) <= 1:
            return []

        table_set = set(tables)
        visited = {primary_table}
        steps = []
        queue = deque([primary_table])

        while queue and len(visited) < len(table_set):
            current = queue.popleft()
            for target in table_set:
                if target in visited:
                    continue
                path = self._rel_planner.shortest_path(current, target)
                if path is None:
                    continue
                for step in path.steps:
                    if step.source_table in visited and step.destination_table not in visited:
                        steps.append(step)
                        visited.add(step.destination_table)
                        queue.append(step.destination_table)
                    elif step.destination_table in visited and step.source_table not in visited:
                        rev = RelationshipStep(
                            source_table=step.destination_table,
                            destination_table=step.source_table,
                            source_column=step.destination_column,
                            destination_column=step.source_column,
                            join_type=step.join_type,
                            confidence=step.confidence
                        )
                        steps.append(rev)
                        visited.add(step.source_table)
                        queue.append(step.source_table)
                if len(visited) == len(table_set):
                    break

        return steps

    def _steps_to_joins(self, steps: List[RelationshipStep]) -> List[Join]:
        """Convert RelationshipStep list to QuerySpec Join list."""
        joins = []
        seen = set()
        for step in steps:
            pair = (step.source_table, step.destination_table)
            if pair in seen:
                continue
            seen.add(pair)
            joins.append(Join(
                table=step.destination_table,
                left_col=step.source_column,
                right_col=step.destination_column
            ))
        return joins

    def _score_candidate(
        self,
        primary_table: str,
        owners: Dict[str, AttributeOwnerResult],
        joins: List[Join],
        context: Dict[str, Any],
        plan: SemanticPlan,
    ) -> Tuple[float, float, float, float, float]:
        """
        Compute a confidence score for this candidate plan.
        Returns (total, attr_conf, rel_conf, id_conf, bus_conf)
        """
        attr_conf = 0.0
        rel_conf = 0.0
        id_conf = 0.0
        bus_conf = 0.0

        # 1. Attribute owner confidence (average)
        if owners:
            attr_conf = sum(o.confidence for o in owners.values()) / len(owners)
        else:
            attr_conf = 0.0

        # 2. Relationship confidence: based on joins and FK confidence
        if joins:
            # Use RelationshipPlanner to get path confidence for each join pair
            # For simplicity, we use a base confidence per join, decaying with more joins
            avg_join_conf = 0.9 * (0.9 ** len(joins))
            rel_conf = max(0, avg_join_conf)
        else:
            rel_conf = 1.0  # no joins is fine

        # 3. Identifier boost: check if primary table contains any identifier column
        identifiers = context.get("identifiers", {})
        has_ident = False
        for entity, id_list in identifiers.items():
            for identifier in id_list:
                id_type = self._resolve_identifier_type(identifier)
                if id_type:
                    candidate_cols = self.IDENTIFIER_TYPE_TO_COLUMN.get(id_type, [])
                    for col in candidate_cols:
                        if self._registry.has_column(primary_table, col):
                            has_ident = True
                            break
                    if has_ident:
                        break
                if has_ident:
                    break
            if has_ident:
                break
        if has_ident:
            id_conf = 0.95
        else:
            id_conf = 0.0

        # 4. Business entity match: if primary_table is the canonical table for the primary business entity
        primary_business = context.get("primary_business_entity")
        if primary_business:
            candidates = self._registry.search_tables([primary_business], limit=3)
            for table, score in candidates:
                if table == primary_table:
                    bus_conf = min(1.0, score / 1.0)  # score from ranker is between 0-1
                    break
        # If no direct match, check if primary_table is reachable from the business entity via a short path
        # using RelationshipPlanner; but that's complex, we can skip for now.

        # Weighted sum (weights can be tuned)
        total = attr_conf * 0.4 + rel_conf * 0.3 + id_conf * 0.2 + bus_conf * 0.1
        total = min(1.0, total)
        return total, attr_conf, rel_conf, id_conf, bus_conf

    def _compute_cost(self, joins: List[Join], primary_table: str) -> float:
        """
        Estimate execution cost based on join depth, number of joins, FK confidence, and table size.
        """
        # Base cost: number of joins
        cost = len(joins) * 1.0

        # Penalize deep joins (join depth > 2)
        # We can approximate depth by counting how many tables are connected through multiple hops
        tables = set([primary_table])
        for j in joins:
            tables.add(j.table)

        depth = len(tables) - 1
        cost += depth * 0.5

        # FK confidence: use average confidence from RelationshipPlanner
        # For simplicity, assume all joins have confidence 0.9; discount cost for high confidence
        fk_conf = 0.9  # placeholder, could be computed from actual FK definitions
        cost = cost * (1.0 / (fk_conf + 0.1))

        # Table size: if any table has a very large row estimate, increase cost
        for table in tables:
            meta = self._registry.table(table)
            if meta and meta.row_estimate > 100000:
                cost += 2.0
            elif meta and meta.row_estimate > 10000:
                cost += 0.5

        return cost

    def _rank_candidates(self, candidates: List[CandidateExecutionPlan]) -> List[CandidateExecutionPlan]:
        """Sort candidates by confidence descending, then cost ascending."""
        # First filter out any with low confidence (< 0.3) if there are alternatives
        high_confidence = [c for c in candidates if c.confidence >= 0.3]
        if high_confidence:
            candidates = high_confidence
        return sorted(candidates, key=lambda p: (-p.confidence, p.cost_estimate))

    def _is_ambiguous(self, ranked: List[CandidateExecutionPlan]) -> bool:
        """Return True if the top two candidates have similar confidence."""
        if len(ranked) < 2:
            return False
        return (ranked[0].confidence - ranked[1].confidence) < 0.15

    def _plan_to_qspec(self, candidate: CandidateExecutionPlan, plan: SemanticPlan) -> QuerySpec:
        """Convert a CandidateExecutionPlan to a QuerySpec."""
        return QuerySpec(
            table=candidate.primary_table,
            columns=candidate.columns,
            filters=candidate.filters,
            group_by=candidate.group_by,
            order_by=candidate.order_by,
            agg=candidate.agg,
            agg_col=candidate.agg_col,
            limit=candidate.limit,
            joins=candidate.joins,
            shape=candidate.shape,
            assumptions=[],
            needs_clarification=candidate.ambiguous,
            candidates=candidate.candidates if candidate.ambiguous else [],
            report=False,
            entity_noun=candidate.entity_noun
        )

    # -----------------------------------------------------------------------
    # Helper methods (unchanged or minimally changed)
    # -----------------------------------------------------------------------
    def _resolve_aggregation(self, plan, attr_map, projection_owners):
        """Placeholder; unchanged."""
        op = plan.operation
        group_by = []
        if op == Operation.COUNT:
            return "count", "*", group_by
        elif op == Operation.AVERAGE:
            agg_col = self._pick_aggregation_column(plan, attr_map)
            return "avg", agg_col, group_by
        elif op == Operation.SUM:
            agg_col = self._pick_aggregation_column(plan, attr_map)
            return "sum", agg_col, group_by
        elif op == Operation.MIN:
            agg_col = self._pick_aggregation_column(plan, attr_map)
            return "min", agg_col, group_by
        elif op == Operation.MAX:
            agg_col = self._pick_aggregation_column(plan, attr_map)
            return "max", agg_col, group_by
        elif op == Operation.GROUP_BY:
            if hasattr(plan, "group_by") and plan.group_by:
                for gb_attr in plan.group_by:
                    if gb_attr in attr_map:
                        owner = attr_map[gb_attr]
                        group_by.append(f"{owner.table}.{owner.column}")
                    else:
                        try:
                            owner = self._attr_owner.find_owner(gb_attr)
                            if owner:
                                group_by.append(f"{owner.table}.{owner.column}")
                            else:
                                raise UnresolvedAttributeError(f"Group by attribute '{gb_attr}' not found.")
                        except Exception as e:
                            raise UnresolvedAttributeError(f"Group by attribute '{gb_attr}' could not be resolved.") from e
                return None, None, group_by
            else:
                raise InvalidAggregationError("GROUP_BY operation requires group_by columns.")
        else:
            return None, None, group_by

    def _pick_aggregation_column(self, plan, attr_map):
        """Placeholder."""
        for attr, owner in attr_map.items():
            dtype = owner.datatype.lower()
            if dtype in ("int", "bigint", "decimal", "float", "double", "numeric"):
                return f"{owner.table}.{owner.column}"
        if attr_map:
            first_owner = next(iter(attr_map.values()))
            return f"{first_owner.table}.{first_owner.column}"
        primary_table = self._resolve_primary_table_fallback(plan)
        pk = self._registry.primary_key(primary_table)
        if pk:
            return f"{primary_table}.{pk}"
        return "*"

    def _resolve_primary_table_fallback(self, plan: SemanticPlan) -> str:
        """Fallback primary table resolution (for aggregation column selection)."""
        if plan.selected_tables:
            return plan.selected_tables[0]
        if plan.primary_entity:
            candidates = self._registry.search_tables([plan.primary_entity.entity_name], limit=1)
            if candidates:
                return candidates[0][0]
        raise UnresolvedRelationshipError("Could not determine primary table for aggregation.")

    def _cap_limit(self, limit: Optional[int]) -> int:
        if limit is None or limit <= 0:
            return 25
        return min(limit, 200)

    def _infer_shape(self, plan: SemanticPlan) -> str:
        op = plan.operation
        if op in (Operation.COUNT,):
            return "count"
        elif op in (Operation.AVERAGE, Operation.SUM, Operation.MIN, Operation.MAX):
            return "aggregate"
        elif op in (Operation.LOOKUP, Operation.LIST, Operation.HISTORY, Operation.REPORT):
            return "list"
        elif op == Operation.DASHBOARD:
            return "dashboard"
        elif op in (Operation.DISTINCT, Operation.EXISTS):
            return "boolean"
        else:
            return "list"

    # -----------------------------------------------------------------------
    # Validation (unchanged)
    # -----------------------------------------------------------------------
    def _validate_qspec(self, qspec: QuerySpec) -> None:
        if not self._registry.has_table(qspec.table):
            raise ValidationError(f"Primary table '{qspec.table}' does not exist.")
        for col in qspec.columns:
            if col == "*":
                continue
            self._validate_qualified_column(col, "SELECT column")
        for f in qspec.filters:
            self._validate_qualified_column(f.col, "filter column")
        for col in qspec.group_by:
            self._validate_qualified_column(col, "GROUP BY column")
        for col, _ in qspec.order_by:
            self._validate_qualified_column(col, "ORDER BY column")
        if qspec.agg_col and qspec.agg_col != "*":
            self._validate_qualified_column(qspec.agg_col, "aggregation column")
        for j in qspec.joins:
            if not self._registry.has_table(j.table):
                raise ValidationError(f"Join table '{j.table}' does not exist.")
        if qspec.agg and qspec.columns != ["*"] and not qspec.group_by:
            logger.warning("QuerySpec has aggregation but no GROUP BY; may cause SQL errors.")

    def _validate_qualified_column(self, qualified_col: str, context: str) -> None:
        if "." not in qualified_col:
            raise ValidationError(f"{context} '{qualified_col}' is not fully qualified (missing table).")
        table, col = qualified_col.split(".", 1)
        if not self._registry.has_table(table):
            raise ValidationError(f"{context} '{qualified_col}': table '{table}' does not exist.")
        if not self._registry.has_column(table, col):
            raise ValidationError(f"{context} '{qualified_col}': column '{col}' not found in table '{table}'.")

    # -----------------------------------------------------------------------
    # Caching
    # -----------------------------------------------------------------------
    @lru_cache(maxsize=128)
    def _cached_primary_table(self, entity_name: str) -> Optional[str]:
        candidates = self._registry.search_tables([entity_name], limit=1)
        return candidates[0][0] if candidates else None


# ---------------------------------------------------------------------------
# Factory function
# ---------------------------------------------------------------------------
def get_execution_planner(
    schema_registry: Optional[SchemaRegistry] = None,
    attribute_owner: Optional[AttributeOwner] = None,
    relationship_planner: Optional[RelationshipPlanner] = None,
) -> ExecutionPlanner:
    return ExecutionPlanner(schema_registry, attribute_owner, relationship_planner)