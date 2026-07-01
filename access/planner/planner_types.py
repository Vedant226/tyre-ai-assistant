"""
planner_types.py

Universal Semantic Planning Data Models

The Semantic Planner never generates SQL.
It only understands the business meaning of a query.

Pipeline:

User Query
    ↓
Semantic Planner
    ↓
SemanticPlan
    ↓
Entity Resolver
    ↓
QuerySpec
    ↓
SQL Compiler
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from enum import Enum


# ==========================================================
# OPERATIONS
# ==========================================================

class Operation(str, Enum):
    LOOKUP = "lookup"
    LIST = "list"
    COUNT = "count"
    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"
    COMPARE = "compare"
    HISTORY = "history"
    TIMELINE = "timeline"
    REPORT = "report"
    DASHBOARD = "dashboard"
    ANALYTICS = "analytics"
    PREDICTION = "prediction"


# ==========================================================
# FILTER
# ==========================================================

@dataclass
class SemanticFilter:
    attribute: str
    operator: str
    value: Any


# ==========================================================
# SORT
# ==========================================================

@dataclass
class SortRule:
    attribute: str
    direction: str = "ASC"


# ==========================================================
# ENTITY
# ==========================================================

@dataclass
class EntityReference:
    entity: str
    identifier_type: str = ""
    identifier_value: Any = None


# ==========================================================
# ATTRIBUTE REQUEST
# ==========================================================

@dataclass
class RequestedAttribute:
    name: str
    owner_table: Optional[str] = None
    confidence: float = 0.0


# ==========================================================
# RELATIONSHIP
# ==========================================================

@dataclass
class RelationshipStep:
    from_table: str
    to_table: str
    join_column: str


# ==========================================================
# COMPLETE SEMANTIC PLAN
# ==========================================================

@dataclass
class SemanticPlan:

    raw_query: str

    operation: Operation

    primary_entity: Optional[EntityReference] = None

    secondary_entities: List[EntityReference] = field(default_factory=list)

    requested_attributes: List[RequestedAttribute] = field(default_factory=list)

    filters: List[SemanticFilter] = field(default_factory=list)

    sorting: List[SortRule] = field(default_factory=list)

    relationships: List[RelationshipStep] = field(default_factory=list)

    aggregation: Optional[str] = None

    group_by: List[str] = field(default_factory=list)

    limit: int = 25

    confidence: float = 0.0

    reasoning: List[str] = field(default_factory=list)

    metadata: Dict[str, Any] = field(default_factory=dict)