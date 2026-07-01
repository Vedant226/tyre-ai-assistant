import re
import json
import logging
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Set, Any, Tuple, Union
from collections import deque, defaultdict
from functools import lru_cache
import threading
from pathlib import Path

# Import actual schema registry
from access.schema_registry import SchemaRegistry

# ==========================================================
# 1. CORE TYPES & ENUMS
# ==========================================================

class Operation(Enum):
    LOOKUP = "LOOKUP"
    LIST = "LIST"
    COUNT = "COUNT"
    AVERAGE = "AVERAGE"
    SUM = "SUM"
    MIN = "MIN"
    MAX = "MAX"
    COMPARE = "COMPARE"
    HISTORY = "HISTORY"
    REPORT = "REPORT"
    ANALYTICS = "ANALYTICS"
    DASHBOARD = "DASHBOARD"
    PREDICTION = "PREDICTION"
    TREND = "TREND"
    GROUP_BY = "GROUP_BY"
    LATEST = "LATEST"
    OLDEST = "OLDEST"
    TOP = "TOP"
    BOTTOM = "BOTTOM"
    DISTINCT = "DISTINCT"
    EXISTS = "EXISTS"
    KPI = "KPI"
    DISTRIBUTION = "DISTRIBUTION"
    UNKNOWN = "UNKNOWN"

class SortOrder(Enum):
    ASC = "ASC"
    DESC = "DESC"

class ConfidenceLevel(Enum):
    HIGH = 0.9
    MEDIUM = 0.7
    LOW = 0.4
    NONE = 0.0

@dataclass
class ConfidenceScore:
    entity: float = 0.0
    identifier: float = 0.0
    attributes: float = 0.0
    operation: float = 0.0
    filters: float = 0.0
    relationships: float = 0.0
    
    @property
    def weighted_score(self) -> float:
        weights = {
            'entity': 0.25,
            'identifier': 0.15,
            'attributes': 0.20,
            'operation': 0.15,
            'filters': 0.15,
            'relationships': 0.10
        }
        total = 0.0
        for attr, weight in weights.items():
            total += getattr(self, attr) * weight
        return round(total, 3)

@dataclass
class FilterCondition:
    attribute: str
    operator: str
    value: Any
    logical_connector: str = "AND"
    group_id: Optional[int] = None

@dataclass
class EntityReference:
    entity_name: str
    identifiers: List[str] = field(default_factory=list)
    attributes: List[str] = field(default_factory=list)
    confidence: float = 1.0
    role: str = "primary"  # primary, secondary, bridge

@dataclass
class SemanticPlan:
    raw_query: str
    normalized_query: str
    operation: Operation
    primary_entity: Optional[EntityReference]
    related_entities: List[EntityReference]
    filters: List[FilterCondition]
    sort_by: Optional[str]
    sort_order: Optional[SortOrder]
    limit: Optional[int]
    offset: Optional[int]
    selected_tables: List[str]
    join_paths: List[str]
    attribute_ownership: Dict[str, str]
    confidence_score: ConfidenceScore
    requires_clarification: bool
    clarification_prompt: Optional[str]
    reasoning_trace: List[str] = field(default_factory=list)
    execution_plan: Optional[Dict[str, Any]] = None

# ==========================================================
# 2. CONFIGURATION LOADER
# ==========================================================

class ConfigLoader:
    """Load all configuration from JSON files"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = Path(config_dir)
        self._cache = {}
        self._lock = threading.Lock()
        
    def load_config(self, config_name: str) -> Dict[str, Any]:
        """Load configuration with caching"""
        if config_name in self._cache:
            return self._cache[config_name]
        
        config_path = self.config_dir / f"{config_name}.json"
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration not found: {config_path}")
        
        with self._lock:
            with open(config_path, 'r') as f:
                config = json.load(f)
            self._cache[config_name] = config
            return config
    
    def get_entity_config(self) -> Dict[str, Any]:
        return self.load_config("entities")
    
    def get_attribute_config(self) -> Dict[str, Any]:
        return self.load_config("attributes")
    
    def get_operation_config(self) -> Dict[str, Any]:
        return self.load_config("operations")
    
    def get_synonym_config(self) -> Dict[str, Any]:
        return self.load_config("synonyms")
    
    def get_identifier_config(self) -> Dict[str, Any]:
        return self.load_config("identifiers")
    
    def get_business_rules_config(self) -> Dict[str, Any]:
        return self.load_config("business_rules")

# ==========================================================
# 3. ENHANCED DETECTORS
# ==========================================================

class QueryNormalizer:
    def __init__(self, synonym_config: Dict[str, Any]):
        self.synonym_config = synonym_config
        self.spell_corrections = synonym_config.get("spell_corrections", {})
    
    def normalize(self, query: str) -> str:
        text = query.lower().strip()
        
        # Apply spell corrections
        for wrong, correct in self.spell_corrections.items():
            text = text.replace(wrong, correct)
        
        # Expand contractions
        contractions = {
            "don't": "do not",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not"
        }
        for contr, expanded in contractions.items():
            text = text.replace(contr, expanded)
        
        # Clean punctuation but preserve important symbols
        text = re.sub(r"[^\w\s\-\.<>=]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        
        return text

class AttributeDetector:
    """Detect business attributes with alias support and candidate ranking"""
    
    def __init__(self, attribute_config: Dict[str, Any], synonym_config: Dict[str, Any]):
        self.attribute_config = attribute_config
        self.attr_synonyms = synonym_config.get("attribute_synonyms", {})
        self.compound_attributes = attribute_config.get("compound_attributes", {})
        
        # Build reverse mapping of synonyms to canonical names
        self.synonym_to_canonical = {}
        for canonical, aliases in self.attr_synonyms.items():
            for alias in aliases:
                self.synonym_to_canonical[alias] = canonical
    
    def detect(self, query: str) -> List[str]:
        """Detect requested business attributes with confidence (return list of canonical names)"""
        detected = []
        query_lower = query.lower()
        
        # First check for exact matches
        for attr in self.attribute_config.get("business_attributes", []):
            if attr.lower() in query_lower:
                detected.append(attr)
        
        # Check synonyms
        for alias, canonical in self.synonym_to_canonical.items():
            if alias.lower() in query_lower:
                if canonical not in detected:
                    detected.append(canonical)
        
        # Check compound attributes
        for compound, components in self.compound_attributes.items():
            if compound.lower() in query_lower:
                detected.extend(components)
        
        return list(set(detected))
    
    def detect_with_confidence(self, query: str) -> List[Tuple[str, float]]:
        """Detect attributes with confidence scores"""
        detected = []
        query_lower = query.lower()
        # simple confidence based on match type
        for attr in self.attribute_config.get("business_attributes", []):
            if attr.lower() in query_lower:
                detected.append((attr, 0.95))
        
        for alias, canonical in self.synonym_to_canonical.items():
            if alias.lower() in query_lower:
                # if canonical already detected, boost confidence? we'll just keep one
                if canonical not in [d[0] for d in detected]:
                    detected.append((canonical, 0.85))
        
        for compound, components in self.compound_attributes.items():
            if compound.lower() in query_lower:
                for comp in components:
                    if comp not in [d[0] for d in detected]:
                        detected.append((comp, 0.75))
        
        # Remove duplicates by merging confidence (take max)
        merged = {}
        for attr, conf in detected:
            if attr not in merged or conf > merged[attr]:
                merged[attr] = conf
        return [(attr, conf) for attr, conf in merged.items()]

class EnhancedIdentifierDetector:
    """Detect all types of identifiers with patterns and confidence"""

    def __init__(self, identifier_config: Dict[str, Any]):
        self.patterns = {}
        
        # Load and compile patterns from config
        for name, pattern in identifier_config.get("patterns", {}).items():
            self.patterns[name] = re.compile(pattern, re.IGNORECASE)
        
        # Context-based patterns
        self.context_patterns = identifier_config.get("context_patterns", {})
        self.mixed_identifiers = identifier_config.get("mixed_identifiers", {})
        self._logger = logging.getLogger(__name__)

    def _extract_context_type(self, context: Any) -> Optional[str]:
        """Helper to extract a context type from various input types."""
        if context is None:
            return None
        if isinstance(context, str):
            return context
        if isinstance(context, dict):
            # Try to infer context type from known keys
            if "tyre_id" in context:
                return "tyre_lookup"
            elif "vehicle_id" in context or "registration" in context:
                return "vehicle_lookup"
            elif "claim_id" in context or "claim_number" in context:
                return "claim_lookup"
            elif "inspection_id" in context:
                return "inspection_lookup"
            elif "identifiers" in context:
                # If we have a list of identifiers, we might derive type from the first one
                id_list = context["identifiers"]
                if id_list and isinstance(id_list, list):
                    first = id_list[0]
                    if isinstance(first, (list, tuple)) and len(first) > 0:
                        id_type = first[0] if isinstance(first, tuple) else "unknown"
                        if id_type in ("tyre_serial", "alphanumeric"):
                            return "tyre_lookup"
                        elif id_type == "vehicle":
                            return "vehicle_lookup"
                        elif id_type == "claim":
                            return "claim_lookup"
                        elif id_type == "invoice":
                            return "invoice_lookup"
                        elif id_type == "inspection":
                            return "inspection_lookup"
            # Default: return None
            return None
        self._logger.warning("Unhandled context type: %s", type(context))
        return None

    def detect(self, query: str, context: Optional[Union[str, Dict]] = None) -> Dict[str, List[str]]:
        """Detect identifiers with context awareness."""
        detected = defaultdict(list)
        
        # Primary pattern detection
        for id_type, pattern in self.patterns.items():
            matches = pattern.findall(query)
            if matches:
                detected[id_type].extend(matches)
        
        # Context-based detection
        ctx_type = self._extract_context_type(context)
        if ctx_type and ctx_type in self.context_patterns:
            for id_type, patterns in self.context_patterns[ctx_type].items():
                for pattern in patterns:
                    matches = re.findall(pattern, query, re.IGNORECASE)
                    if matches:
                        detected[id_type].extend(matches)
        
        # Mixed identifier detection
        for combination, parts in self.mixed_identifiers.items():
            if all(part in detected for part in parts):
                # Combine parts into a single identifier
                combined = " ".join([str(detected[part][0]) for part in parts if detected[part]])
                detected[combination].append(combined)
        
        return dict(detected)
    
    def detect_with_confidence(self, query: str, context: Optional[Union[str, Dict]] = None) -> List[Tuple[str, str, float]]:
        """Return (id_type, id_value, confidence)."""
        results = []
        ctx_type = self._extract_context_type(context)
        for id_type, pattern in self.patterns.items():
            for match in pattern.finditer(query):
                value = match.group(0)
                conf = 0.9  # base confidence
                # Boost if context matches
                if ctx_type and ctx_type in self.context_patterns:
                    if id_type in self.context_patterns[ctx_type]:
                        conf = 0.95
                results.append((id_type, value, conf))
        return results

class EnhancedEntityDetector:
    """Multi-entity detection with ranking and confidence"""
    
    def __init__(self, entity_config: Dict[str, Any], synonym_config: Dict[str, Any]):
        self.entity_config = entity_config
        self.entity_synonyms = synonym_config.get("entity_synonyms", {})
        self.entity_priority = entity_config.get("priority", {})
        self.context_rules = entity_config.get("context_rules", {})
        
        # Build reverse mapping
        self.synonym_to_entity = {}
        for entity, aliases in self.entity_synonyms.items():
            for alias in aliases:
                self.synonym_to_entity[alias] = entity
    
    def detect(self, query: str, context: Optional[Dict] = None) -> List[EntityReference]:
        """Detect entities with confidence scores"""
        detected = []
        query_lower = query.lower()
        
        # Detect entities by synonyms and direct mentions
        for word in query_lower.split():
            if word in self.synonym_to_entity:
                entity_name = self.synonym_to_entity[word]
                confidence = self._calculate_entity_confidence(word, entity_name, context)
                detected.append(EntityReference(
                    entity_name=entity_name,
                    confidence=confidence
                ))
        
        # Also detect entity from context (if not found in query)
        if not detected and context:
            # fallback: use last entity from context?
            pass
        
        # Apply context rules
        if context:
            detected = self._apply_context_rules(detected, context)
        
        # Rank and deduplicate
        detected = self._rank_entities(detected)
        
        return detected
    
    def detect_with_confidence(self, query: str, context: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """Return entity candidates with confidence (without EntityReference objects)"""
        detected = []
        query_lower = query.lower()
        for word in query_lower.split():
            if word in self.synonym_to_entity:
                entity_name = self.synonym_to_entity[word]
                confidence = self._calculate_entity_confidence(word, entity_name, context)
                detected.append((entity_name, confidence))
        # deduplicate
        merged = {}
        for entity, conf in detected:
            if entity not in merged or conf > merged[entity]:
                merged[entity] = conf
        return [(entity, conf) for entity, conf in merged.items()]
    
    def _calculate_entity_confidence(self, mention: str, entity: str, 
                                    context: Optional[Dict]) -> float:
        """Calculate confidence score for entity detection"""
        score = 0.7  # Base score
        
        # Priority boost
        if entity in self.entity_priority:
            score += 0.2
        
        # Context boost
        if context and entity in self.context_rules:
            rule = self.context_rules[entity]
            if all(k in context and context[k] == v for k, v in rule.get("conditions", {}).items()):
                score += 0.1
        
        return min(score, 1.0)
    
    def _apply_context_rules(self, entities: List[EntityReference], 
                            context: Dict) -> List[EntityReference]:
        """Apply context-based rules to entity detection"""
        for entity in entities:
            if entity.entity_name in self.context_rules:
                rule = self.context_rules[entity.entity_name]
                if "mandatory_with" in rule:
                    # Check if mandatory entity is present
                    pass
        return entities
    
    def _rank_entities(self, entities: List[EntityReference]) -> List[EntityReference]:
        """Rank entities by confidence and priority"""
        # Remove duplicates keeping highest confidence
        entity_map = {}
        for entity in entities:
            if entity.entity_name not in entity_map or entity.confidence > entity_map[entity.entity_name].confidence:
                entity_map[entity.entity_name] = entity
        
        # Sort by confidence descending
        return sorted(entity_map.values(), key=lambda x: x.confidence, reverse=True)

class EnhancedFilterDetector:
    """Comprehensive filter detection with support for complex conditions"""
    
    def __init__(self, attribute_config: Dict[str, Any]):
        self.attribute_config = attribute_config
        self.filter_templates = attribute_config.get("filter_templates", {})
        self.date_formats = attribute_config.get("date_formats", [])
        self.comparison_operators = {
            ">": "greater_than",
            "<": "less_than",
            ">=": "greater_than_equal",
            "<=": "less_than_equal",
            "=": "equal",
            "!=": "not_equal"
        }
    
    def detect(self, query: str) -> List[FilterCondition]:
        """Detect filter conditions from query"""
        filters = []
        query_lower = query.lower()
        
        # 1. Numeric range filters
        range_pattern = r'(\w+)\s*(>=|<=|>|<|=|!=)\s*([0-9.]+)'
        for match in re.finditer(range_pattern, query_lower):
            attr, op, value = match.groups()
            if attr in self.attribute_config.get("filterable_attributes", []):
                filters.append(FilterCondition(
                    attribute=attr,
                    operator=op,
                    value=float(value)
                ))
        
        # 2. Between filters
        between_pattern = r'(\w+)\s+(between)\s+([0-9.]+)\s+(and)\s+([0-9.]+)'
        for match in re.finditer(between_pattern, query_lower):
            attr, _, low, _, high = match.groups()
            filters.extend([
                FilterCondition(attribute=attr, operator=">=", value=float(low), 
                              logical_connector="AND", group_id=1),
                FilterCondition(attribute=attr, operator="<=", value=float(high),
                              logical_connector="AND", group_id=1)
            ])
        
        # 3. Date filters
        date_pattern = r'(\w+)\s*(on|before|after|between)\s*([\d-]+)'
        for match in re.finditer(date_pattern, query_lower):
            attr, op, date = match.groups()
            if attr in self.attribute_config.get("date_attributes", []):
                # Convert date to standard format
                pass
        
        # 4. IN filters
        in_pattern = r'(\w+)\s+(in)\s*\(([^)]+)\)'
        for match in re.finditer(in_pattern, query_lower):
            attr, _, values = match.groups()
            values_list = [v.strip().strip("'\"") for v in values.split(',')]
            filters.append(FilterCondition(
                attribute=attr,
                operator="IN",
                value=values_list
            ))
        
        # 5. LIKE filters
        like_pattern = r'(\w+)\s+(like|contains)\s+(["\'])([^"\']+)\3'
        for match in re.finditer(like_pattern, query_lower):
            attr, op, _, value = match.groups()
            filters.append(FilterCondition(
                attribute=attr,
                operator="LIKE",
                value=f"%{value}%"
            ))
        
        # 6. Status filters from business language
        if "active" in query_lower:
            filters.append(FilterCondition("status", "=", "Active"))
        if "inactive" in query_lower:
            filters.append(FilterCondition("status", "=", "Inactive"))
        
        # 7. Template-based filters
        for template_name, template in self.filter_templates.items():
            if template_name in query_lower:
                for condition in template.get("conditions", []):
                    filters.append(FilterCondition(**condition))
        
        return filters

class BusinessRuleEngine:
    """Apply business rules to convert domain language to filters"""
    
    def __init__(self, business_rules_config: Dict[str, Any]):
        self.rules = business_rules_config.get("rules", {})
        self.thresholds = business_rules_config.get("thresholds", {})
    
    def apply_rules(self, query: str, current_filters: List[FilterCondition]) -> List[FilterCondition]:
        """Apply business rules to generate filters"""
        result_filters = current_filters.copy()
        query_lower = query.lower()
        
        # Health indicators
        if "healthy" in query_lower or "good" in query_lower:
            if "tyre" in query_lower:
                # Apply tyre health rules
                result_filters.append(FilterCondition(
                    attribute="avg_nsd",
                    operator=">=",
                    value=self.thresholds.get("tyre_healthy_nsd", 3.0)
                ))
                result_filters.append(FilterCondition(
                    attribute="defect_count",
                    operator="=",
                    value=0
                ))
        
        if "unsafe" in query_lower or "dangerous" in query_lower:
            if "tyre" in query_lower:
                result_filters.append(FilterCondition(
                    attribute="avg_nsd",
                    operator="<",
                    value=self.thresholds.get("tyre_unsafe_nsd", 2.0)
                ))
                result_filters.append(FilterCondition(
                    attribute="critical_defects",
                    operator=">",
                    value=0
                ))
        
        # Status rules
        if "scrap" in query_lower:
            result_filters.append(FilterCondition(
                attribute="status",
                operator="IN",
                value=["Scrap", "Retread"]
            ))
        
        return result_filters

class EnhancedSortLimitDetector:
    """Detect sorting and limiting with automatic column detection"""
    
    def __init__(self, attribute_config: Dict[str, Any]):
        self.attribute_config = attribute_config
        self.sort_keywords = attribute_config.get("sort_keywords", {})
        self.limit_patterns = attribute_config.get("limit_patterns", {})
    
    def detect(self, query: str) -> Tuple[Optional[str], Optional[SortOrder], Optional[int], Optional[int]]:
        """Detect sort column, order, limit and offset"""
        sort_col = None
        sort_order = None
        limit = None
        offset = None
        
        query_lower = query.lower()
        
        # Detect sorting column
        for keyword, column in self.sort_keywords.get("columns", {}).items():
            if keyword in query_lower:
                sort_col = column
                break
        
        # Detect sort order
        desc_keywords = self.sort_keywords.get("desc", ["latest", "newest", "highest", "descending", "top"])
        asc_keywords = self.sort_keywords.get("asc", ["oldest", "lowest", "ascending", "bottom"])
        
        if any(kw in query_lower for kw in desc_keywords):
            sort_order = SortOrder.DESC
        elif any(kw in query_lower for kw in asc_keywords):
            sort_order = SortOrder.ASC
        
        # Detect limit
        for pattern_name, pattern in self.limit_patterns.get("numeric", {}).items():
            match = re.search(pattern, query)
            if match:
                limit = int(match.group(1))
                break
        
        # Detect offset/pagination
        offset_match = re.search(r'page\s+(\d+)', query_lower)
        if offset_match:
            page = int(offset_match.group(1))
            offset = (page - 1) * (limit or 20)
        
        return sort_col, sort_order, limit, offset

# ==========================================================
# 4. BUSINESS REASONING LAYER (ENHANCED)
# ==========================================================

@dataclass
class BusinessAttributeOwner:
    """Represents a business entity that owns an attribute."""
    entity: str
    attribute: str
    confidence: float
    is_primary: bool = False
    is_ambiguous: bool = False
    candidates: List[str] = field(default_factory=list)

@dataclass
class BusinessRelationship:
    """Represents a business relationship between entities."""
    source: str
    target: str
    confidence: float
    relationship_type: str = "related"
    distance: int = 1
    path: List[str] = field(default_factory=list)

@dataclass
class BusinessSemanticPlan:
    """Schema-independent semantic plan with candidate ranking."""
    query: str
    operation: Operation
    primary_entity: Optional[str]
    related_entities: List[str]
    requested_attributes: List[str]
    attribute_owners: Dict[str, List[BusinessAttributeOwner]]  # attribute -> list of owners
    business_relationships: List[BusinessRelationship]
    filters: List[FilterCondition]
    sort_by: Optional[str]
    sort_order: Optional[SortOrder]
    limit: Optional[int]
    offset: Optional[int]
    confidence_score: ConfidenceScore
    reasoning_trace: List[str]
    ambiguity: bool
    clarification_candidates: List[Dict[str, Any]]

class BusinessGraph:
    """
    Represents a graph of business entities and their relationships.
    Supports traversal and path discovery.
    """
    def __init__(self, entity_config: Dict[str, Any]):
        self.nodes: Set[str] = set(entity_config.keys())
        self.edges: Dict[str, Set[str]] = defaultdict(set)
        self.edge_confidences: Dict[Tuple[str, str], float] = {}
        self.edge_reasons: Dict[Tuple[str, str], str] = {}
        
        # Build from entity_config
        for entity, data in entity_config.items():
            for related in data.get("related_entities", []):
                if related in self.nodes:
                    self.edges[entity].add(related)
                    self.edges[related].add(entity)
                    # Default confidence: high if directly related
                    self.edge_confidences[(entity, related)] = 0.9
                    self.edge_confidences[(related, entity)] = 0.9
                    self.edge_reasons[(entity, related)] = "configured"
                    self.edge_reasons[(related, entity)] = "configured"
        
        # Also derive relationships from attribute sharing?
        # We can build from attribute_to_entity mapping if available
        # but we'll keep it simple for now.

    def get_neighbors(self, entity: str) -> List[str]:
        return list(self.edges.get(entity, set()))

    def get_edge_confidence(self, source: str, target: str) -> float:
        return self.edge_confidences.get((source, target), 0.0)

    def find_paths(self, start: str, end: str, max_depth: int = 4) -> List[List[str]]:
        """Find all paths between start and end using BFS up to max_depth."""
        if start == end:
            return [[start]]
        paths = []
        queue = deque([(start, [start])])
        while queue:
            node, path = queue.popleft()
            if len(path) > max_depth:
                continue
            for neighbor in self.edges.get(node, []):
                if neighbor in path:
                    continue
                new_path = path + [neighbor]
                if neighbor == end:
                    paths.append(new_path)
                else:
                    queue.append((neighbor, new_path))
        return paths
    
    def shortest_path(self, start: str, end: str) -> Optional[List[str]]:
        if start == end:
            return [start]
        queue = deque([(start, [start])])
        visited = {start}
        while queue:
            node, path = queue.popleft()
            for neighbor in self.edges.get(node, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    new_path = path + [neighbor]
                    if neighbor == end:
                        return new_path
                    queue.append((neighbor, new_path))
        return None

class SemanticPathFinder:
    """
    Finds semantic paths between business entities and attributes.
    """
    def __init__(self, graph: BusinessGraph, attribute_to_entity: Dict[str, Set[str]]):
        self.graph = graph
        self.attribute_to_entity = attribute_to_entity

    def find_paths_for_attributes(self, primary_entity: Optional[str], attributes: List[str]) -> Dict[str, List[List[str]]]:
        """
        For each attribute, find paths from primary_entity (if any) to the entity that owns the attribute.
        Returns: {attribute: [path1, path2, ...]}
        """
        result = {}
        if not primary_entity:
            # If no primary entity, try to find entity owners for attributes
            for attr in attributes:
                owners = self.attribute_to_entity.get(attr, [])
                if owners:
                    # No path, just list owners
                    result[attr] = [[owner] for owner in owners]
            return result
        
        for attr in attributes:
            owners = self.attribute_to_entity.get(attr, [])
            if not owners:
                result[attr] = []  # no owner
                continue
            paths = []
            for owner in owners:
                if owner == primary_entity:
                    paths.append([primary_entity])
                else:
                    # Try to find shortest path
                    path = self.graph.shortest_path(primary_entity, owner)
                    if path:
                        paths.append(path)
                    else:
                        # No path found; treat as related via bridge? we can skip
                        pass
            # Rank paths: shorter paths first
            paths.sort(key=lambda p: len(p))
            result[attr] = paths
        return result

    def discover_relationships(self, entities: List[str], max_depth: int = 2) -> List[BusinessRelationship]:
        """
        Discover relationships between a list of entities.
        For each pair, find shortest path if not directly connected.
        """
        relationships = []
        for i in range(len(entities)):
            for j in range(i+1, len(entities)):
                src, tgt = entities[i], entities[j]
                path = self.graph.shortest_path(src, tgt)
                if path:
                    distance = len(path) - 1
                    conf = self.graph.edge_confidences.get((src, tgt), 0.5) * (0.9 ** (distance-1))
                    relationships.append(BusinessRelationship(
                        source=src,
                        target=tgt,
                        confidence=min(conf, 1.0),
                        distance=distance,
                        path=path
                    ))
                else:
                    # No path; add low confidence relationship
                    relationships.append(BusinessRelationship(
                        source=src,
                        target=tgt,
                        confidence=0.1,
                        distance=999,
                        path=[]
                    ))
        return relationships

class SemanticRanker:
    """
    Rank candidate semantic plans and paths based on multiple factors.
    """
    def __init__(self):
        pass

    def rank_entity_candidates(self, candidates: List[Tuple[str, float]], context: Optional[Dict] = None) -> List[Tuple[str, float]]:
        """Rank entity candidates by confidence and context."""
        # Base ranking: sort by confidence descending
        ranked = sorted(candidates, key=lambda x: x[1], reverse=True)
        # Apply context boost if available
        if context and context.get("last_entity"):
            # boost if entity matches last_entity
            last = context["last_entity"]
            for i, (entity, conf) in enumerate(ranked):
                if entity == last:
                    ranked[i] = (entity, min(1.0, conf + 0.1))
            # re-sort
            ranked = sorted(ranked, key=lambda x: x[1], reverse=True)
        return ranked

    def rank_attribute_owners(self, owners: List[BusinessAttributeOwner], primary_entity: Optional[str]) -> List[BusinessAttributeOwner]:
        """Rank attribute owners by confidence and relevance."""
        ranked = sorted(owners, key=lambda x: x.confidence, reverse=True)
        # Boost if owner is primary entity
        if primary_entity:
            for owner in ranked:
                if owner.entity == primary_entity:
                    owner.confidence = min(1.0, owner.confidence + 0.15)
            ranked = sorted(ranked, key=lambda x: x.confidence, reverse=True)
        return ranked

    def rank_paths(self, paths: List[List[str]], primary_entity: Optional[str], target_entity: Optional[str]) -> List[List[str]]:
        """Rank paths by length and confidence."""
        # shorter paths first
        paths.sort(key=lambda p: len(p))
        return paths

    def rank_semantic_plans(self, plans: List[BusinessSemanticPlan]) -> List[BusinessSemanticPlan]:
        """Rank complete semantic plans by overall confidence."""
        return sorted(plans, key=lambda p: p.confidence_score.weighted_score, reverse=True)

class BusinessReasoner:
    """
    Enhanced business reasoner that reasons from entities AND attributes,
    discovers paths, and generates ranked candidates.
    """
    def __init__(self, entity_config: Dict[str, Any], attribute_config: Dict[str, Any]):
        self.entity_config = entity_config
        self.attribute_config = attribute_config
        # Build graph
        self.graph = BusinessGraph(entity_config)
        # Build attribute_to_entity mapping
        self.attribute_to_entity = self._build_attribute_to_entity()
        self.path_finder = SemanticPathFinder(self.graph, self.attribute_to_entity)
        self.ranker = SemanticRanker()

    def _build_attribute_to_entity(self) -> Dict[str, Set[str]]:
        """Map attributes to entities that own them."""
        mapping = defaultdict(set)
        # From entities.json
        for entity, data in self.entity_config.items():
            for attr in data.get("important_attributes", []):
                mapping[attr].add(entity)
        # From attributes.json
        for attr in self.attribute_config.get("business_attributes", []):
            # We don't have entity association in attributes.json directly,
            # but we can infer from compound_attributes or just leave as empty.
            pass
        # For compound attributes, map each component to the same entity? Not straightforward.
        return mapping

    def _resolve_attribute_owners(self, attribute: str, primary_entity: Optional[str], related_entities: List[str]) -> List[BusinessAttributeOwner]:
        """
        Return possible business entity owners for an attribute with confidence.
        """
        candidates = []
        # Use config mapping
        for entity in self.attribute_to_entity.get(attribute, []):
            conf = 0.8
            if entity == primary_entity:
                conf += 0.2
            elif entity in related_entities:
                conf += 0.1
            # Also consider graph distance?
            if primary_entity:
                path = self.graph.shortest_path(primary_entity, entity)
                if path:
                    # boost for shorter path
                    distance = len(path) - 1
                    if distance == 0:
                        conf += 0.1
                    elif distance == 1:
                        conf += 0.05
            candidates.append(BusinessAttributeOwner(
                entity=entity,
                attribute=attribute,
                confidence=min(1.0, conf)
            ))
        # If no candidates, try to infer from attribute name (simple heuristic)
        if not candidates:
            for entity in self.entity_config.keys():
                if attribute in entity or entity in attribute:
                    candidates.append(BusinessAttributeOwner(
                        entity=entity,
                        attribute=attribute,
                        confidence=0.5
                    ))
        # Sort by confidence descending
        candidates.sort(key=lambda x: x.confidence, reverse=True)
        # Mark ambiguity if top two have close confidence
        if len(candidates) > 1 and (candidates[0].confidence - candidates[1].confidence) < 0.15:
            candidates[0].is_ambiguous = True
            candidates[0].candidates = [c.entity for c in candidates[:3]]
        return candidates[:5]  # return top 5

    def reason(self, 
               entities: List[EntityReference],
               attributes: List[str],
               operation: Operation,
               context: Optional[Dict]) -> List[BusinessSemanticPlan]:
        """
        Perform business reasoning and return a list of candidate business semantic plans.
        """
        trace = []
        trace.append("Starting business reasoning")
        
        # 1. Build entity candidates
        entity_candidates = [(e.entity_name, e.confidence) for e in entities] if entities else []
        # If no entities, try to infer from attributes
        if not entity_candidates:
            for attr in attributes:
                owners = self.attribute_to_entity.get(attr, [])
                for owner in owners:
                    entity_candidates.append((owner, 0.6))
        
        # Rank entity candidates
        ranked_entities = self.ranker.rank_entity_candidates(entity_candidates, context)
        trace.append(f"Ranked entity candidates: {ranked_entities}")
        
        # 2. For each primary entity candidate, build semantic plan
        plans = []
        for primary_entity, primary_conf in ranked_entities[:3]:  # top 3 candidates
            trace.append(f"Building plan for primary entity: {primary_entity}")
            related_entities = [e for e, c in ranked_entities if e != primary_entity][:3]
            
            # 3. Resolve attribute owners
            attribute_owners = {}
            for attr in attributes:
                owners = self._resolve_attribute_owners(attr, primary_entity, related_entities)
                attribute_owners[attr] = owners
                trace.append(f"Attribute '{attr}' owners: {[(o.entity, o.confidence) for o in owners]}")
            
            # 4. Discover relationships
            all_entities = [primary_entity] + related_entities
            relationships = self.path_finder.discover_relationships(all_entities, max_depth=3)
            trace.append(f"Discovered relationships: {[(r.source, r.target, r.confidence) for r in relationships]}")
            
            # 5. Compute confidence
            confidence = ConfidenceScore()
            confidence.entity = primary_conf
            # Attribute confidence: average of best owner confidences
            if attribute_owners:
                best_owner_confs = [owners[0].confidence if owners else 0.0 for owners in attribute_owners.values()]
                confidence.attributes = sum(best_owner_confs) / len(best_owner_confs) if best_owner_confs else 0.0
            else:
                confidence.attributes = 0.0
            confidence.operation = 0.9 if operation != Operation.UNKNOWN else 0.3
            confidence.relationships = sum(r.confidence for r in relationships) / max(1, len(relationships))
            
            # 6. Create plan
            plan = BusinessSemanticPlan(
                query="",  # not used
                operation=operation,
                primary_entity=primary_entity,
                related_entities=related_entities,
                requested_attributes=attributes,
                attribute_owners=attribute_owners,
                business_relationships=relationships,
                filters=[],  # will be added later
                sort_by=None,
                sort_order=None,
                limit=None,
                offset=None,
                confidence_score=confidence,
                reasoning_trace=trace,
                ambiguity=False,
                clarification_candidates=[]
            )
            plans.append(plan)
        
        # 7. Rank plans
        ranked_plans = self.ranker.rank_semantic_plans(plans)
        return ranked_plans

# ==========================================================
# 5. ENHANCED PLANNERS
# ==========================================================

class EnhancedRelationshipPlanner:
    """Plan database relationships with foreign key support"""
    
    def __init__(self, schema_registry: SchemaRegistry):
        self.schema_registry = schema_registry
        self._path_cache = {}
        self._lock = threading.Lock()
    
    @lru_cache(maxsize=1000)
    def _find_shortest_path(self, start_table: str, end_table: str) -> List[str]:
        """Find shortest path between tables using BFS"""
        if start_table == end_table:
            return [start_table]
        
        queue = deque([(start_table, [start_table])])
        visited = {start_table}
        
        while queue:
            current, path = queue.popleft()
            
            # Get foreign key relationships
            fks = self.schema_registry.fks_from(current)
            for fk in fks:
                neighbor = fk.ref_table
                if neighbor not in visited:
                    if neighbor == end_table:
                        return path + [neighbor]
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
            # Also check incoming references
            for table, meta in self.schema_registry.tables.items():
                if table == current:
                    continue
                for fk in meta.fks:
                    if fk.ref_table == current and table not in visited:
                        if table == end_table:
                            return path + [table]
                        visited.add(table)
                        queue.append((table, path + [table]))
        return []
    
    def plan_joins(self, tables: List[str]) -> List[str]:
        """Plan join paths with circular relationship protection"""
        if len(tables) < 2:
            return []
        
        joins = []
        visited_paths = set()
        
        for i in range(len(tables) - 1):
            src, tgt = tables[i], tables[i+1]
            path = self._find_shortest_path(src, tgt)
            
            if path:
                for j in range(len(path) - 1):
                    src_tbl, tgt_tbl = path[j], path[j+1]
                    join_key = f"{src_tbl}_{tgt_tbl}"
                    
                    if join_key not in visited_paths:
                        fk = None
                        for f in self.schema_registry.fks_from(src_tbl):
                            if f.ref_table == tgt_tbl:
                                fk = f
                                break
                        if fk:
                            joins.append(f"{src_tbl} JOIN {tgt_tbl} ON {src_tbl}.{fk.column} = {tgt_tbl}.{fk.ref_column}")
                        else:
                            # Try reverse
                            for f in self.schema_registry.fks_from(tgt_tbl):
                                if f.ref_table == src_tbl:
                                    # swap: tgt_tbl.column = src_tbl.ref_column
                                    joins.append(f"{src_tbl} JOIN {tgt_tbl} ON {tgt_tbl}.{f.column} = {src_tbl}.{f.ref_column}")
                                    break
                            else:
                                # fallback
                                joins.append(f"{src_tbl} JOIN {tgt_tbl} ON {src_tbl}.id = {tgt_tbl}.id")
                        visited_paths.add(join_key)
        
        return joins

class AutomaticTableSelector:
    """Select appropriate tables based on entities and requested attributes using SchemaRegistry"""
    
    def __init__(self, schema_registry: SchemaRegistry):
        self.schema_registry = schema_registry
        self.table_priorities = {
            "primary": 3,
            "secondary": 2,
            "bridge": 1
        }
    
    def select_tables(self, entities: List[EntityReference], 
                     requested_attributes: List[str]) -> Tuple[List[str], List[str]]:
        """
        Select primary and secondary tables
        Returns: (selected_tables, bridge_tables)
        """
        selected_tables = []
        bridge_tables = []
        
        # Start with primary entity tables
        if entities:
            for entity in entities:
                table_name = self._find_table_for_entity(entity.entity_name)
                if table_name:
                    selected_tables.append(table_name)
                    entity.role = "primary" if entity == entities[0] else "secondary"
        
        # Add tables for requested attributes
        for attr in requested_attributes:
            table = self._find_table_for_attribute(attr)
            if table and table not in selected_tables:
                selected_tables.append(table)
        
        # Find bridge tables if needed
        if len(selected_tables) > 1:
            for table in selected_tables:
                for other in selected_tables:
                    if table != other:
                        bridge = self._find_bridge_table(table, other)
                        if bridge and bridge not in bridge_tables:
                            bridge_tables.append(bridge)
        
        return selected_tables, bridge_tables
    
    def _find_table_for_entity(self, entity_name: str) -> Optional[str]:
        """Find the most likely table for an entity using SchemaRegistry."""
        candidates = self.schema_registry.rank_tables(entity_name)
        if candidates:
            return candidates[0].table
        return None
    
    def _find_table_for_attribute(self, attribute: str) -> Optional[str]:
        """Find the table that likely contains this attribute."""
        for table, meta in self.schema_registry.tables.items():
            if attribute in meta.columns:
                return table
        return None
    
    def _find_bridge_table(self, table1: str, table2: str) -> Optional[str]:
        """Find a bridge table connecting two tables."""
        for table, meta in self.schema_registry.tables.items():
            if table == table1 or table == table2:
                continue
            refs = {fk.ref_table for fk in meta.fks}
            if table1 in refs and table2 in refs:
                return table
        return None

class EnhancedAttributeOwnershipResolver:
    """Resolve attribute ownership with automatic table mapping"""
    
    def __init__(self, schema_registry: SchemaRegistry):
        self.schema_registry = schema_registry
        self._ownership_cache = {}
    
    def resolve(self, requested_attributes: List[str], 
                selected_tables: List[str]) -> Dict[str, str]:
        """Map each attribute to its owning table"""
        ownership = {}
        
        for attr in requested_attributes:
            if attr in self._ownership_cache:
                ownership[attr] = self._ownership_cache[attr]
                continue
            
            # Try to find in selected tables first
            found = False
            for table in selected_tables:
                if self.schema_registry.has_column(table, attr):
                    ownership[attr] = table
                    self._ownership_cache[attr] = table
                    found = True
                    break
            
            # If not found, search all tables
            if not found:
                table = self._find_table_for_attribute(attr)
                if table:
                    ownership[attr] = table
                    self._ownership_cache[attr] = table
        
        return ownership
    
    def _find_table_for_attribute(self, attribute: str) -> Optional[str]:
        """Find the table that likely contains this attribute."""
        for table, meta in self.schema_registry.tables.items():
            if attribute in meta.columns:
                return table
        return None

class QueryRewriteEngine:
    """Convert business language to structured queries"""
    
    def __init__(self, business_rules: Dict[str, Any], attribute_config: Dict[str, Any]):
        self.business_rules = business_rules
        self.attribute_config = attribute_config
        self.rewrite_rules = business_rules.get("rewrite_rules", {})
    
    def rewrite(self, query: str) -> str:
        """Apply query rewrite rules"""
        rewritten = query.lower()
        
        for pattern, replacement in self.rewrite_rules.items():
            rewritten = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)
        
        # Expand abbreviations
        for abbr, full in self.attribute_config.get("abbreviations", {}).items():
            rewritten = rewritten.replace(abbr.lower(), full.lower())
        
        return rewritten

# ==========================================================
# 6. ENHANCED ORCHESTRATOR (SEMANTIC PLANNER)
# ==========================================================

class SemanticPlanner:
    """Production-ready universal semantic planner with business reasoning layer"""
    
    def __init__(self, schema_registry: SchemaRegistry, config_dir: str = "config"):
        self.config_loader = ConfigLoader(config_dir)
        self.schema_registry = schema_registry
        
        # Load configurations
        self.entity_config = self.config_loader.get_entity_config()
        self.attribute_config = self.config_loader.get_attribute_config()
        self.operation_config = self.config_loader.get_operation_config()
        self.synonym_config = self.config_loader.get_synonym_config()
        self.identifier_config = self.config_loader.get_identifier_config()
        self.business_rules_config = self.config_loader.get_business_rules_config()
        
        # Initialize detectors
        self.normalizer = QueryNormalizer(self.synonym_config)
        self.attribute_detector = AttributeDetector(self.attribute_config, self.synonym_config)
        self.id_detector = EnhancedIdentifierDetector(self.identifier_config)
        self.entity_detector = EnhancedEntityDetector(self.entity_config, self.synonym_config)
        self.filter_detector = EnhancedFilterDetector(self.attribute_config)
        self.business_rule_engine = BusinessRuleEngine(self.business_rules_config)
        self.sort_limit_detector = EnhancedSortLimitDetector(self.attribute_config)
        
        # Initialize business reasoner (schema-independent)
        self.business_reasoner = BusinessReasoner(self.entity_config, self.attribute_config)
        
        # Initialize planners
        self.relationship_planner = EnhancedRelationshipPlanner(schema_registry)
        self.table_selector = AutomaticTableSelector(schema_registry)
        self.attribute_resolver = EnhancedAttributeOwnershipResolver(schema_registry)
        self.query_rewriter = QueryRewriteEngine(self.business_rules_config, self.attribute_config)
        
        # Initialize context and validation
        self.context_manager = ContextManager()
        self.validator = SemanticValidator(self.schema_registry)
        self.execution_planner = ExecutionPlanner()  # legacy
        
        self._lock = threading.Lock()
        self._logger = logging.getLogger(__name__)
    
    def build_plan(self, raw_query: str, context: Optional[Dict] = None) -> SemanticPlan:
        """Build semantic plan with comprehensive analysis"""
        
        with self._lock:
            trace = []
            trace.append(f"Received raw query: {raw_query}")
            
            # ---------- PHASE 1: Preprocessing ----------
            rewritten_query = self.query_rewriter.rewrite(raw_query)
            trace.append(f"Rewritten: {rewritten_query}")
            
            norm_query = self.normalizer.normalize(rewritten_query)
            trace.append(f"Normalized: {norm_query}")
            
            # ---------- PHASE 2: Detection ----------
            # Detect identifiers from query
            identifiers = self.id_detector.detect(raw_query, context)
            
            # Merge identifiers from router context if present
            if context and isinstance(context, dict):
                router_ids = context.get("identifiers")
                if router_ids and isinstance(router_ids, list):
                    for id_tuple in router_ids:
                        # id_tuple could be (type, value) or just value
                        if isinstance(id_tuple, (list, tuple)) and len(id_tuple) == 2:
                            id_type, id_value = id_tuple
                            if id_type in identifiers:
                                if id_value not in identifiers[id_type]:
                                    identifiers[id_type].append(id_value)
                            else:
                                identifiers[id_type] = [id_value]
                        elif isinstance(id_tuple, str):
                            # If it's just a string, treat as unknown type
                            if "unknown" not in identifiers:
                                identifiers["unknown"] = []
                            if id_tuple not in identifiers["unknown"]:
                                identifiers["unknown"].append(id_tuple)
                    trace.append("Merged router identifiers")
            
            trace.append(f"Detected Identifiers: {identifiers}")
            
            requested_attributes = self.attribute_detector.detect(norm_query)
            trace.append(f"Detected Attributes: {requested_attributes}")
            
            entities = self.entity_detector.detect(norm_query, context)
            entities = self.context_manager.merge_context(norm_query, entities, context)
            trace.append(f"Detected Entities: {[e.entity_name for e in entities]}")
            
            filters = self.filter_detector.detect(norm_query)
            filters = self.business_rule_engine.apply_rules(norm_query, filters)
            trace.append(f"Applied Filters: {len(filters)} conditions")
            
            operation = self._detect_operation(norm_query)
            trace.append(f"Inferred Operation: {operation.name}")
            
            sort_col, sort_order, limit, offset = self.sort_limit_detector.detect(norm_query)
            trace.append(f"Sort: {sort_col} {sort_order}, Limit: {limit}, Offset: {offset}")
            
            # ---------- PHASE 3: Business Reasoning ----------
            business_plans = self.business_reasoner.reason(
                entities=entities,
                attributes=requested_attributes,
                operation=operation,
                context=context
            )
            
            # Take the best plan (first)
            if not business_plans:
                # No plan found; fallback to simple plan from first entity
                primary_entity = entities[0] if entities else None
                business_plan = BusinessSemanticPlan(
                    query=raw_query,
                    operation=operation,
                    primary_entity=primary_entity.entity_name if primary_entity else None,
                    related_entities=[e.entity_name for e in entities[1:]] if entities else [],
                    requested_attributes=requested_attributes,
                    attribute_owners={},
                    business_relationships=[],
                    filters=filters,
                    sort_by=sort_col,
                    sort_order=sort_order,
                    limit=limit,
                    offset=offset,
                    confidence_score=ConfidenceScore(),
                    reasoning_trace=["Fallback: no business plan generated"],
                    ambiguity=False,
                    clarification_candidates=[]
                )
            else:
                business_plan = business_plans[0]  # best ranked
                trace.extend(business_plan.reasoning_trace)
            
            # ---------- PHASE 4: Physical Planning ----------
            # Build EntityReferences from business_plan
            primary_entity_ref = None
            if business_plan.primary_entity:
                primary_entity_ref = EntityReference(
                    entity_name=business_plan.primary_entity,
                    confidence=business_plan.confidence_score.entity if business_plan.confidence_score.entity else 0.9
                )
            related_entity_refs = [
                EntityReference(entity_name=e, confidence=0.8) for e in business_plan.related_entities
            ]
            
            # Select tables using the business plan
            all_entities = [primary_entity_ref] + related_entity_refs if primary_entity_ref else related_entity_refs
            selected_tables, bridge_tables = self.table_selector.select_tables(all_entities, business_plan.requested_attributes)
            all_tables = selected_tables + bridge_tables
            trace.append(f"Selected Tables: {all_tables}")
            
            # Plan relationships (joins)
            join_paths = self.relationship_planner.plan_joins(all_tables)
            trace.append(f"Planned Joins: {join_paths}")
            
            # Resolve attribute ownership to physical tables
            attribute_ownership = self.attribute_resolver.resolve(business_plan.requested_attributes, all_tables)
            trace.append(f"Attribute Ownership: {attribute_ownership}")
            
            # Build entity references for final plan
            final_primary_entity = primary_entity_ref
            final_related_entities = related_entity_refs
            
            # Calculate combined confidence score
            # Use business plan confidence as base, adjust with physical planning confidence
            confidence = self._calculate_confidence(
                entities, identifiers, requested_attributes, 
                operation, filters, all_tables, business_plan.confidence_score
            )
            trace.append(f"Confidence Score: {confidence.weighted_score}")
            
            # ---------- PHASE 5: Build Final Plan ----------
            plan = SemanticPlan(
                raw_query=raw_query,
                normalized_query=norm_query,
                operation=operation,
                primary_entity=final_primary_entity,
                related_entities=final_related_entities,
                filters=filters,
                sort_by=sort_col,
                sort_order=sort_order,
                limit=limit,
                offset=offset,
                selected_tables=all_tables,
                join_paths=join_paths,
                attribute_ownership=attribute_ownership,
                confidence_score=confidence,
                requires_clarification=False,
                clarification_prompt=None,
                reasoning_trace=trace
            )
            
            # ---------- PHASE 6: Validation & Clarification ----------
            # Check ambiguity
            if business_plan.ambiguity:
                plan.requires_clarification = True
                plan.clarification_prompt = "I found multiple possible interpretations. Could you clarify?"
                plan.reasoning_trace.append("Ambiguity detected in business reasoning")
                return plan
            
            is_valid, error_msg = self.validator.validate(plan)
            if not is_valid:
                plan.requires_clarification = True
                plan.clarification_prompt = self._generate_clarification(plan, error_msg)
                trace.append(f"Validation Failed: {error_msg}")
            else:
                # Generate execution plan
                plan.execution_plan = self.execution_planner.generate(plan)
                self.context_manager.save(plan)
            
            return plan
    
    def _detect_operation(self, query: str) -> Operation:
        """Detect operation with context awareness"""
        query_lower = query.lower()
        
        # Check for analytics/KPI operations
        if any(kw in query_lower for kw in ["dashboard", "kpi", "metrics", "overview"]):
            return Operation.DASHBOARD
        
        if any(kw in query_lower for kw in ["trend", "trends", "over time"]):
            return Operation.TREND
        
        if any(kw in query_lower for kw in ["distribution", "breakdown", "by"]):
            return Operation.DISTRIBUTION
        
        # Check for aggregation operations
        if "count" in query_lower or "how many" in query_lower:
            return Operation.COUNT
        if "average" in query_lower or "avg" in query_lower:
            return Operation.AVERAGE
        if "sum" in query_lower or "total" in query_lower:
            return Operation.SUM
        if "min" in query_lower or "minimum" in query_lower:
            return Operation.MIN
        if "max" in query_lower or "maximum" in query_lower:
            return Operation.MAX
        
        # Check for analysis operations
        if "compare" in query_lower:
            return Operation.COMPARE
        if "history" in query_lower:
            return Operation.HISTORY
        if "predict" in query_lower or "forecast" in query_lower:
            return Operation.PREDICTION
        
        # Check for list/lookup operations
        if "show" in query_lower or "list" in query_lower:
            return Operation.LIST
        if "find" in query_lower or "get" in query_lower:
            return Operation.LOOKUP
        
        return Operation.LOOKUP
    
    def _calculate_confidence(self, entities: List[EntityReference], 
                            identifiers: Dict[str, List[str]],
                            attributes: List[str], operation: Operation,
                            filters: List[FilterCondition], 
                            tables: List[str],
                            business_confidence: ConfidenceScore) -> ConfidenceScore:
        """Calculate comprehensive confidence scores, incorporating business reasoning"""
        
        confidence = ConfidenceScore()
        
        # Entity confidence (use max from detection, boost from business if available)
        if entities:
            confidence.entity = max(e.confidence for e in entities)
        else:
            confidence.entity = business_confidence.entity
        
        # Identifier confidence
        if identifiers:
            confidence.identifier = min(1.0, len(identifiers) * 0.3)
        else:
            confidence.identifier = 0.0
        
        # Attribute confidence
        if attributes:
            confidence.attributes = min(1.0, len(attributes) * 0.2)
        confidence.attributes = max(confidence.attributes, business_confidence.attributes)
        
        # Operation confidence
        if operation != Operation.UNKNOWN:
            confidence.operation = 0.9
        else:
            confidence.operation = 0.3
        
        # Filter confidence
        if filters:
            confidence.filters = min(1.0, len(filters) * 0.2)
        else:
            confidence.filters = 0.0
        
        # Relationship confidence
        if len(tables) > 1:
            # Use business confidence for relationships
            confidence.relationships = business_confidence.relationships
        else:
            confidence.relationships = 1.0
        
        return confidence
    
    def _generate_clarification(self, plan: SemanticPlan, error_msg: str) -> str:
        """Generate targeted clarification questions"""
        if "Could not identify" in error_msg:
            return "Could you specify which entity you're asking about (e.g., tyre, vehicle, branch)?"
        if "Missing relationship" in error_msg:
            return "I need more information about how these entities are related."
        if "attribute" in error_msg.lower():
            return "Could you provide more specific attribute names for your query?"
        return f"I need clarification: {error_msg}"

# ==========================================================
# 7. EXECUTION PLANNER (LEGACY, KEPT FOR COMPATIBILITY)
# ==========================================================

class ExecutionPlanner:
    """Convert SemanticPlan to executable QuerySpec"""
    
    def generate(self, plan: SemanticPlan) -> Dict[str, Any]:
        """Generate execution plan from semantic plan"""
        execution_plan = {
            "query_type": plan.operation.value,
            "tables": plan.selected_tables,
            "joins": plan.join_paths,
            "select_columns": [],
            "where_clauses": [],
            "group_by": [],
            "having": [],
            "order_by": None,
            "limit": plan.limit,
            "offset": plan.offset
        }
        
        # Map attributes to select columns
        for attr, table in plan.attribute_ownership.items():
            execution_plan["select_columns"].append(f"{table}.{attr}")
        
        # Convert filters to where clauses
        for filter_cond in plan.filters:
            execution_plan["where_clauses"].append({
                "column": filter_cond.attribute,
                "operator": filter_cond.operator,
                "value": filter_cond.value
            })
        
        # Add sorting
        if plan.sort_by:
            execution_plan["order_by"] = {
                "column": plan.sort_by,
                "order": plan.sort_order.value if plan.sort_order else "ASC"
            }
        
        return execution_plan

# ==========================================================
# 8. CONTEXT & VALIDATION
# ==========================================================

class ContextManager:
    """Complete conversational memory management"""
    
    def __init__(self):
        self.history: List[SemanticPlan] = []
        self.conversation_state: Dict[str, Any] = {}
    
    def merge_context(self, query: str, current_entities: List[EntityReference],
                     context: Optional[Dict]) -> List[EntityReference]:
        """Merge current entities with context"""
        if not current_entities:
            # Check for follow-up queries
            if any(w in query for w in ["it", "this", "them", "those"]):
                if self.history and self.history[-1].primary_entity:
                    return [self.history[-1].primary_entity]
            
            # Check for comparison context
            if "compare" in query.lower() and self.history:
                if len(self.history) >= 2:
                    # Create comparison entity from previous query
                    return self.history[-1].related_entities
        
        return current_entities
    
    def save(self, plan: SemanticPlan):
        """Save plan to history with state tracking"""
        self.history.append(plan)
        
        # Update conversation state
        self.conversation_state["last_entity"] = plan.primary_entity.entity_name if plan.primary_entity else None
        self.conversation_state["last_operation"] = plan.operation.value
        self.conversation_state["context_depth"] = len(self.history)

class SemanticValidator:
    """Comprehensive validation of semantic plans"""
    
    def __init__(self, schema_registry: SchemaRegistry):
        self.schema_registry = schema_registry
        self._logger = logging.getLogger(__name__)
    
    def validate(self, plan: SemanticPlan) -> Tuple[bool, Optional[str]]:
        """Validate all aspects of the semantic plan"""
        
        # Validate entity
        if not plan.primary_entity and plan.operation not in [Operation.DASHBOARD, Operation.KPI]:
            return False, "Could not identify a primary entity to query."
        
        # Validate attributes
        if plan.attribute_ownership:
            for attr, table in plan.attribute_ownership.items():
                if not self.schema_registry.has_column(table, attr):
                    return False, f"Attribute '{attr}' not found in table '{table}'."
        
        # Validate relationships
        if len(plan.selected_tables) > 1 and not plan.join_paths:
            return False, "Missing relationships between selected tables."
        
        # Validate operation compatibility
        valid_ops = self._get_operations_for_entity(plan.primary_entity)
        if valid_ops and plan.operation not in valid_ops:
            return False, f"Operation '{plan.operation.value}' not supported for entity '{plan.primary_entity.entity_name}'."
        
        # Validate identifier types
        if plan.primary_entity and plan.primary_entity.identifiers:
            valid_id_types = self._get_valid_identifiers(plan.primary_entity.entity_name)
            for identifier in plan.primary_entity.identifiers:
                if not self._validate_identifier_type(identifier, valid_id_types):
                    return False, f"Invalid identifier format for entity '{plan.primary_entity.entity_name}'."
        
        return True, None
    
    def _get_operations_for_entity(self, entity: Optional[EntityReference]) -> List[Operation]:
        """Get valid operations for entity"""
        if not entity:
            return []
        
        # Default operations for all entities (config-driven fallback)
        defaults = [Operation.LOOKUP, Operation.LIST, Operation.COUNT]
        # TODO: Load entity-specific operations from config instead of hardcoding
        # For backward compatibility, keep a fallback map but warn.
        entity_ops = {
            "tyre": [Operation.AVERAGE, Operation.COMPARE, Operation.HISTORY, Operation.PREDICTION],
            "vehicle": [Operation.COMPARE, Operation.HISTORY],
            "inspection": [Operation.TREND, Operation.ANALYTICS]
        }
        ops = entity_ops.get(entity.entity_name.lower(), [])
        return defaults + ops
    
    def _get_valid_identifiers(self, entity_name: str) -> List[str]:
        """Get valid identifier types for entity"""
        # Load from config or fallback
        entity_identifiers = {
            "tyre": ["tyre_serial", "uuid", "inspection_id"],
            "vehicle": ["vehicle_no", "uuid", "invoice_number"],
            "branch": ["branch_id", "uuid"]
        }
        return entity_identifiers.get(entity_name.lower(), ["uuid"])
    
    def _validate_identifier_type(self, identifier: str, valid_types: List[str]) -> bool:
        """Validate identifier format"""
        # Basic format validation
        for id_type in valid_types:
            if id_type == "uuid" and re.match(r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$', identifier, re.I):
                return True
            if id_type == "vehicle_no" and re.match(r'^[A-Z]{2}[-\s]?\d{1,2}[-\s]?[A-Z]{1,2}[-\s]?\d{4}$', identifier, re.I):
                return True
            if id_type == "tyre_serial" and re.match(r'^TYR[0-9A-Z]{6,10}$', identifier, re.I):
                return True
        return False

# ==========================================================
# 9. MAIN ENTRY POINT
# ==========================================================

def create_semantic_planner(schema_registry: SchemaRegistry, 
                           config_dir: str = "config") -> SemanticPlanner:
    """Factory function to create semantic planner instance"""
    return SemanticPlanner(schema_registry, config_dir)