"""
Layered intent classification for the Universal Database Intelligence Engine.

This router is purely a high-level classifier that determines whether a query
is a database query, a greeting, a knowledge question, or something else.

It is config-driven, schema-independent, and does NOT perform business
semantic analysis. All business reasoning is deferred to the Semantic Planner.

The router preserves backward compatibility with existing intents, but routes
all database-like queries to Intent.DB_QUERY, letting the downstream planner
determine the specific operation (lookup, aggregation, comparison, etc.).

The identifier extraction is precision-first, multi-stage, and config-driven.
"""

from __future__ import annotations

import re
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, List, Tuple, Set, FrozenSet, Dict, Union

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Intent Enum (preserved for backward compatibility)
# ---------------------------------------------------------------------------
class Intent(str, Enum):
    TYRE_HEALTH = "tyre_health"
    ANALYTICS = "analytics"
    ANALYTICS_COUNT = "analytics_count"
    COMPARE = "compare"
    PREDICTIVE = "predictive"
    RECOMMENDATION = "recommendation"
    FOLLOWUP = "followup"
    TYRE_ATTRIBUTE = "tyre_attribute"
    GLOSSARY = "glossary"
    KNOWLEDGE = "knowledge"
    GENERAL = "general"
    GREETING = "greeting"
    REPLACEMENT_RANK = "replacement_rank"
    MERGED_KNOWLEDGE = "merged_knowledge"
    DB_QUERY = "db_query"  # Generic database query


@dataclass
class RouteResult:
    intent: Intent
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Identifier extraction data structures
# ---------------------------------------------------------------------------
@dataclass
class IdentifierResult:
    """Result of a single identifier extraction."""
    value: str
    type: str              # e.g., "vehicle_number", "tyre_serial", "invoice_id"
    confidence: float      # 0.0 - 1.0
    source: str            # "regex", "context", "fallback"
    matched_pattern: str   # The pattern name that matched
    entity_hint: Optional[str] = None  # e.g., "tyre", "vehicle", "claim"


@dataclass
class IdentifierPattern:
    """Definition of an identifier pattern from configuration."""
    name: str
    regex: str
    confidence: float
    entity_hint: Optional[str] = None
    source: str = "config"


# ---------------------------------------------------------------------------
# Configuration Manager (with dependency injection support)
# ---------------------------------------------------------------------------
class IntentRouterConfig:
    """Centralised, injectable configuration for the intent router."""

    def __init__(self, config_dir: Optional[Path] = None):
        self.config_dir = config_dir or Path(__file__).parent.parent.parent / "config"
        self._entities: Dict[str, Any] = {}
        self._attributes: Dict[str, Any] = {}
        self._synonyms: Dict[str, Any] = {}
        self._identifiers: Dict[str, Any] = {}
        self._identifier_patterns: List[IdentifierPattern] = []
        self._load_configs()
        self._build_identifier_patterns()

    def _load_configs(self) -> None:
        """Load configuration files with error logging."""
        try:
            with open(self.config_dir / "entities.json", "r", encoding="utf-8") as f:
                self._entities = json.load(f)
        except Exception as e:
            logger.warning("Could not load entities.json: %s", e)
            self._entities = {}

        try:
            with open(self.config_dir / "attributes.json", "r", encoding="utf-8") as f:
                self._attributes = json.load(f)
        except Exception as e:
            logger.warning("Could not load attributes.json: %s", e)
            self._attributes = {}

        try:
            with open(self.config_dir / "synonyms.json", "r", encoding="utf-8") as f:
                self._synonyms = json.load(f)
        except Exception as e:
            logger.warning("Could not load synonyms.json: %s", e)
            self._synonyms = {}

        try:
            with open(self.config_dir / "identifiers.json", "r", encoding="utf-8") as f:
                self._identifiers = json.load(f)
        except Exception as e:
            logger.warning("Could not load identifiers.json: %s", e)
            self._identifiers = {}

    def _build_identifier_patterns(self) -> None:
        """Build IdentifierPattern list from identifiers.json."""
        patterns = self._identifiers.get("patterns", {})
        for name, pattern_def in patterns.items():
            regex = pattern_def.get("regex")
            if not regex:
                continue
            confidence = pattern_def.get("confidence", 0.95)
            entity_hint = pattern_def.get("entity_hint")
            self._identifier_patterns.append(
                IdentifierPattern(
                    name=name,
                    regex=regex,
                    confidence=confidence,
                    entity_hint=entity_hint,
                    source="config"
                )
            )
        # Add fallback generic pattern (low confidence, only used if no explicit match)
        self._identifier_patterns.append(
            IdentifierPattern(
                name="generic_alphanumeric",
                regex=r'[A-Za-z0-9\-_]{6,20}',
                confidence=0.55,
                entity_hint=None,
                source="fallback"
            )
        )

    def get_identifier_patterns(self) -> List[IdentifierPattern]:
        return self._identifier_patterns

    def get_business_keywords(self) -> FrozenSet[str]:
        """Return all business keywords (entity names, attributes, synonyms)."""
        keywords = set()
        for entity, data in self._entities.items():
            keywords.add(entity.lower())
            for alias in data.get("aliases", []):
                keywords.add(alias.lower())
            for synonym in data.get("synonyms", []):
                keywords.add(synonym.lower())
        for attr in self._attributes.get("business_attributes", []):
            keywords.add(attr.lower())
        for comp_attr in self._attributes.get("compound_attributes", {}).keys():
            keywords.add(comp_attr.lower())
        extra = {"serial number", "serial no", "serial", "tyre serial", "tire serial",
                 "registration no", "plate number", "vehicle number", "claim number",
                 "invoice number", "purchase order", "po number"}
        keywords.update(extra)
        return frozenset(keywords)

    def get_database_verbs(self) -> FrozenSet[str]:
        return frozenset({
            "show", "fetch", "find", "list", "display", "give", "retrieve",
            "lookup", "search", "view", "return", "get", "select",
            "count", "total", "average", "maximum", "minimum", "latest", "oldest",
            "highest", "lowest", "which", "where", "when",
        })

    def get_relationship_phrases(self) -> FrozenSet[str]:
        phrases = set()
        for entity in self._entities.keys():
            phrases.add(f"of {entity}")
            phrases.add(f"for {entity}")
            phrases.add(f"related to {entity}")
            phrases.add(f"belonging to {entity}")
        return frozenset(phrases)


# ---------------------------------------------------------------------------
# Identifier Extractor (precision-first, multi-stage)
# ---------------------------------------------------------------------------
class IdentifierExtractor:
    """
    Extracts identifiers from text using a multi-stage pipeline.

    Stages:
      1. Explicit patterns (from config) – high confidence.
      2. Context-aware extraction (future, but we incorporate basic context via patterns).
      3. Generic fallback – low confidence, only if nothing else matched.
    """

    def __init__(self, patterns: List[IdentifierPattern]):
        self.patterns = patterns
        self._compiled: List[Tuple[re.Pattern, IdentifierPattern]] = []
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Compile regex patterns once."""
        for pat in self.patterns:
            try:
                regex = re.compile(pat.regex, re.IGNORECASE)
                self._compiled.append((regex, pat))
            except re.error as e:
                logger.warning("Invalid regex for pattern '%s': %s", pat.name, e)

    def extract(self, text: str) -> List[IdentifierResult]:
        """
        Extract identifiers from text, returning a list of IdentifierResult.
        Results are sorted by confidence descending, and overlapping matches are resolved.
        """
        # Stage 1 & 2: Use explicit patterns (including context-sensitive patterns)
        # We'll collect all matches, then resolve overlaps by choosing the highest confidence.
        raw_matches: List[Tuple[IdentifierResult, int, int]] = []  # (result, start, end)

        # First, run all explicit patterns (excluding fallback)
        for regex, pat in self._compiled:
            if pat.source == "fallback":
                continue  # skip fallback for now
            for match in regex.finditer(text):
                value = match.group(0)
                result = IdentifierResult(
                    value=value,
                    type=pat.name,
                    confidence=pat.confidence,
                    source=pat.source,
                    matched_pattern=pat.name,
                    entity_hint=pat.entity_hint
                )
                raw_matches.append((result, match.start(), match.end()))

        # Stage 3: Generic fallback (only if no explicit match found)
        if not raw_matches:
            # Use the fallback pattern (if present)
            for regex, pat in self._compiled:
                if pat.source == "fallback":
                    for match in regex.finditer(text):
                        value = match.group(0)
                        # But we must still avoid common business keywords: we use a small stoplist
                        # of very common English words that are unlikely to be identifiers.
                        stopwords = {"the", "a", "an", "of", "for", "on", "at", "to", "in", "with", "without",
                                     "and", "or", "but", "not", "is", "are", "was", "were", "be", "been", "being"}
                        if value.lower() in stopwords:
                            continue
                        result = IdentifierResult(
                            value=value,
                            type=pat.name,
                            confidence=pat.confidence,
                            source=pat.source,
                            matched_pattern=pat.name,
                            entity_hint=None
                        )
                        raw_matches.append((result, match.start(), match.end()))
                    break  # only one fallback pattern

        # Resolve overlaps: if multiple matches overlap, keep the one with highest confidence.
        # We'll sort by start, then by confidence descending.
        raw_matches.sort(key=lambda x: (x[1], -x[0].confidence))
        resolved: List[IdentifierResult] = []
        i = 0
        while i < len(raw_matches):
            cur_result, cur_start, cur_end = raw_matches[i]
            # Check for overlap with next matches
            j = i + 1
            while j < len(raw_matches) and raw_matches[j][1] < cur_end:
                # If the next match has higher confidence, replace current.
                if raw_matches[j][0].confidence > cur_result.confidence:
                    cur_result = raw_matches[j][0]
                    cur_start, cur_end = raw_matches[j][1], raw_matches[j][2]
                j += 1
            # Also, if the next match starts at the same position but has higher confidence, we've already handled it.
            resolved.append(cur_result)
            i = j

        # Deduplicate by value (keep highest confidence)
        seen = {}
        for r in resolved:
            if r.value not in seen or r.confidence > seen[r.value].confidence:
                seen[r.value] = r
        resolved = list(seen.values())

        # Sort by confidence descending
        resolved.sort(key=lambda x: x.confidence, reverse=True)
        return resolved


# ---------------------------------------------------------------------------
# Default global config (used unless injected)
# ---------------------------------------------------------------------------
_default_config = IntentRouterConfig()


# ---------------------------------------------------------------------------
# Core router class (for dependency injection)
# ---------------------------------------------------------------------------
class IntentRouter:
    """
    Lightweight intent classifier that only determines high-level routing.

    It does not attempt to understand business semantics; it only detects
    whether a query is a database query, a greeting, knowledge, etc.
    """

    # Threshold for DB classification (score >= threshold -> DB_QUERY)
    DB_THRESHOLD = 4

    def __init__(self, config: Optional[IntentRouterConfig] = None):
        self.config = config or _default_config
        self._business_keywords: FrozenSet[str] = self.config.get_business_keywords()
        self._database_verbs: FrozenSet[str] = self.config.get_database_verbs()
        self._relationship_phrases: FrozenSet[str] = self.config.get_relationship_phrases()

        # Initialize identifier extractor with patterns from config
        self._identifier_extractor = IdentifierExtractor(self.config.get_identifier_patterns())

        # Existing regex patterns (kept for backward compatibility)
        self._compare_re = re.compile(
            r"compare\s+(?:tyre|tire)?\s*#?\s*([A-Za-z0-9\-_]+)\s+"
            r"(?:and|vs|with|to|&)\s+"
            r"(?:tyre|tire)?\s*#?\s*([A-Za-z0-9\-_]+)",
            re.IGNORECASE,
        )
        self._count_signal_re = re.compile(
            r"(?:how\s+many|total\s+(?:tyre|tire)s?|"
            r"(?:count|number)\s+of\s+(?:tyre|tire)|"
            r"(?:tyre|tire)\s+count)",
            re.IGNORECASE,
        )
        self._greeting_re = re.compile(
            r"^(?:hello|hi|hey|hola|greetings|good\s+(?:morning|evening|afternoon|day))",
            re.IGNORECASE,
        )
        self._followup_pronouns = re.compile(r"\b(it|this|that|these|those)\b", re.IGNORECASE)
        self._followup_phrases = (
            r"^(?:tell\s+me\s+more|more\s+details?|elaborate|explain\s+more)",
            r"^(?:why\s+is\s+that|what\s+else|can\s+you\s+explain|go\s+on|continue)",
            r"^(?:and\??|so\??|meaning\??|how\s+so)",
            r"^(?:what\s+do\s+you\s+mean|what\s+about\s+it)",
            r"^(?:is\s+(?:that|it|this)\s+(?:bad|good|safe|okay|dangerous))",
            r"^(?:should\s+i\s+replace\s+(?:it|this|that))",
            r"^(?:replace\s+(?:it|this|that)|replace\s+this)",
            r"^(?:what\s+(?:is|went)\s+(?:wrong|the\s+defect)\s+with\s+(?:it|this|that))",
            r"^(?:what\s+is\s+the\s+defect)",
            r"^(?:why\s+is\s+(?:it|this|that)\s+(?:critical|risky|bad|unsafe|worn|damaged|unhealthy))",
            r"^(?:is\s+(?:it|this|that)\s+safe)",
            r"^(?:what\s+(?:should|can)\s+i\s+do|what\s+(?:next|now))",
            r"^(?:how\s+(?:to\s+fix|can\s+i\s+fix)\s+(?:it|this|that))",
            r"^(?:thanks?|thank\s+you|thx|got\s+it|ok(?:ay)?|cool|great|nice)",
            r"^(?:can\s+(?:it|this|that)\s+be\s+(?:fixed|saved|repaired))",
            r"^(?:how\s+(?:long|far)\s+(?:will|can)\s+(?:it|this|that))",
            r"^(?:is\s+this\s+(?:ok|okay|fine|safe|dangerous|risky))",
        )
        self._tyre_ref_re = re.compile(r"(?:tyre|tire)\s*#?\s*(\d+)", re.IGNORECASE)

        # Aggregation/analytics words for scoring
        self._aggregation_words = frozenset({
            "average", "avg", "sum", "total", "count", "number", "minimum", "min",
            "maximum", "max", "median", "mean", "distribution", "breakdown", "overview"
        })

        # Filter words
        self._filter_words = frozenset({
            "with", "without", "having", "not", "below", "above", "under", "over",
            "between", "from", "to", "before", "after", "on", "in", "at"
        })

    # -----------------------------------------------------------------------
    # Public methods
    # -----------------------------------------------------------------------
    def classify(self, user_text: str, current_tyre_id: Optional[str] = None) -> RouteResult:
        """
        Classify the intent of the user query.

        The router uses a decision tree with fallback to scoring:
        1. Greeting
        2. Compare (alphanumeric support)
        3. Count (legacy)
        4. Follow-up
        5. Knowledge/Glossary
        6. Database query: confidence scoring
        7. Fallback to GENERAL
        """
        text = self._normalize(user_text)
        has_tyre_context = current_tyre_id is not None

        # 1. Greeting
        if self._is_greeting(text):
            return RouteResult(Intent.GREETING, 0.95, {})

        # 2. Compare
        compare = self._compare_re.search(text)
        if compare:
            return RouteResult(
                Intent.COMPARE,
                0.98,
                {"tyre_id_1": compare.group(1), "tyre_id_2": compare.group(2)},
            )

        # 3. Count (legacy)
        if self._is_count_query(text):
            numbers = re.findall(r"\d+(?:\.\d+)?", text)
            return RouteResult(Intent.ANALYTICS_COUNT, 0.96, {"numbers": numbers, "raw": text})

        # 4. Follow-up
        if self._is_followup(text, has_tyre_context):
            return RouteResult(Intent.FOLLOWUP, 0.88, {"tyre_id": current_tyre_id} if current_tyre_id else {})

        # 5. Knowledge / Glossary
        knowledge_intent = self._detect_knowledge(text)
        if knowledge_intent:
            return RouteResult(knowledge_intent, 0.85, {})

        # 6. Database query detection via confidence scoring
        score, metadata = self._compute_db_score(text)
        if score >= self.DB_THRESHOLD:
            return RouteResult(Intent.DB_QUERY, min(1.0, score / 10.0), metadata)

        # 7. If nothing matches, GENERAL
        return RouteResult(Intent.GENERAL, 0.5, {})

    # -----------------------------------------------------------------------
    # Database scoring logic (uses new identifier extraction)
    # -----------------------------------------------------------------------
    def _compute_db_score(self, text: str) -> Tuple[int, Dict[str, Any]]:
        """
        Compute a score for database likelihood and extract metadata.

        Returns (score, metadata)
        """
        score = 0
        metadata: Dict[str, Any] = {}

        # 1. Identifier extraction (new)
        identifiers = self._identifier_extractor.extract(text)
        if identifiers:
            score += 4  # strong signal
            # Store rich identifier metadata
            metadata["identifiers"] = [
                {
                    "value": id.value,
                    "type": id.type,
                    "confidence": id.confidence,
                    "entity_hint": id.entity_hint,
                }
                for id in identifiers
            ]

        # 2. Business keyword / entity mention (+3)
        if self._has_business_keyword(text):
            score += 3

        # 3. Database verb (+2)
        if self._has_database_verb(text):
            score += 2

        # 4. Relationship phrase (+2)
        if self._has_relationship_phrase(text):
            score += 2

        # 5. Attribute keyword (+2)
        if self._has_attribute_keyword(text):
            score += 2

        # 6. Count/aggregation signals (+2)
        if self._has_aggregation(text):
            score += 2

        # 7. Compare pattern (+2)
        if self._compare_re.search(text):
            score += 2

        # 8. Filter words (+1)
        if self._has_filter_words(text):
            score += 1

        # 9. Tyre reference (numeric) (+1)
        if self._tyre_ref_re.search(text):
            score += 1

        # 10. Other hints: if the text looks like a code
        if self._looks_like_code(text):
            score += 2

        # Clamp score
        score = min(score, 10)
        return score, metadata

    def _has_attribute_keyword(self, text: str) -> bool:
        attribute_keywords = {
            "defect", "claim", "warranty", "supplier", "inventory", "purchase",
            "retread", "branch", "vehicle", "installation", "removal", "pressure",
            "remaining life", "severity", "inspection", "tread depth", "mileage",
            "odometer", "analytics", "serial", "brand", "model", "size", "type"
        }
        for kw in attribute_keywords:
            if kw in text:
                return True
        return False

    def _has_relationship_phrase(self, text: str) -> bool:
        return any(phrase in text for phrase in self._relationship_phrases)

    def _has_aggregation(self, text: str) -> bool:
        return any(word in text for word in self._aggregation_words)

    def _has_filter_words(self, text: str) -> bool:
        return any(word in text for word in self._filter_words)

    def _looks_like_code(self, text: str) -> bool:
        cleaned = re.sub(r'\s+', ' ', text).strip()
        if len(cleaned) < 10:
            if re.search(r'\d', cleaned) and not any(v in cleaned for v in self._database_verbs):
                return True
        if re.match(r'^[A-Za-z0-9\-_]{4,}$', cleaned):
            return True
        return False

    # -----------------------------------------------------------------------
    # Existing helper methods (unchanged, but we keep them)
    # -----------------------------------------------------------------------
    def _normalize(self, text: str) -> str:
        t = text.lower().strip()
        for wrong, right in (
            ("alingment", "alignment"),
            ("aligment", "alignment"),
            ("alignement", "alignment"),
        ):
            t = t.replace(wrong, right)
        return t

    def _contains_any(self, text: str, terms: FrozenSet[str]) -> bool:
        return any(term in text for term in terms)

    def _has_database_verb(self, text: str) -> bool:
        words = set(re.findall(r'\b[a-z]+\b', text))
        return bool(words & self._database_verbs)

    def _has_business_keyword(self, text: str) -> bool:
        for kw in self._business_keywords:
            if kw in text:
                return True
        return False

    def _extract_tyre_id(self, text: str) -> Optional[str]:
        match = self._tyre_ref_re.search(text)
        return match.group(1) if match else None

    def _is_count_query(self, text: str) -> bool:
        return bool(self._count_signal_re.search(text))

    def _is_greeting(self, text: str) -> bool:
        if self._greeting_re.search(text):
            return True
        if any(w in text for w in ("how are you", "who are you", "your name", "what can you", "help")):
            return True
        return False

    def _is_followup(self, text: str, has_tyre_context: bool) -> bool:
        for pattern in self._followup_phrases:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        if has_tyre_context and self._followup_pronouns.search(text):
            if not self._tyre_ref_re.search(text) and not self._is_count_query(text):
                if not self._has_database_verb(text):
                    return True
        return False

    def _detect_knowledge(self, text: str) -> Optional[Intent]:
        knowledge_starts = (
            "what is", "what are", "what does", "why does", "why do",
            "why is", "why are", "explain", "define", "meaning of",
            "difference between", "how does",
        )
        for phrase in knowledge_starts:
            if text.startswith(phrase):
                if self._has_business_keyword(text):
                    return Intent.GLOSSARY
                return Intent.KNOWLEDGE
        return None


# ---------------------------------------------------------------------------
# Global factory functions (backward compatibility)
# ---------------------------------------------------------------------------
def classify_intent(
    user_text: str,
    current_tyre_id: Optional[str] = None,
) -> RouteResult:
    router = get_router()
    return router.classify(user_text, current_tyre_id)


_router: Optional[IntentRouter] = None


def get_router(config: Optional[IntentRouterConfig] = None) -> IntentRouter:
    global _router
    if _router is None or config is not None:
        _router = IntentRouter(config)
    return _router


def is_db_intent(intent: Intent) -> bool:
    non_db = {Intent.GREETING, Intent.KNOWLEDGE, Intent.GENERAL, Intent.GLOSSARY}
    return intent not in non_db


# ---------------------------------------------------------------------------
# For testing / direct usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    router = IntentRouter()
    tests = [
        "Show defect id of tyre C14127352023",
        "Compare BT001923 and C004521",
        "How many suppliers?",
        "What is NSD?",
        "Hello",
        "Show warranty of tyre A123456",
        "Latest inspection of tyre V07273",
        "tyre serial no HIRJASDL002",
        "show defect id of tyre HIRJASDL002",
        "HIRJASDL002",
        "RJ14AB1234",
        "BT001923",
        "C14127352023",
        "Supplier Rahul Tyres",
        "Invoice INV0023",
        "Claim CLM001",
        "Inspection INS22",
        "V07273",
        "warehouse",
        "customer",
        "supplier",
        "serial",
        "defect",
        "inventory",
    ]
    for t in tests:
        result = router.classify(t)
        print(f"{t:50} -> {result.intent} (conf={result.confidence:.2f}, meta={result.metadata})")