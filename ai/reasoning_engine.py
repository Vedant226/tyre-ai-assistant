"""
Reasoning Engine

Determines the reasoning strategy that the AI
should use before generating a response.

The goal is to separate:
- Intent (WHAT the user wants)
from
- Reasoning (HOW the AI should think)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
from threading import Lock
import hashlib
import json
from enum import Enum

from ai.intent_detection import IntentObject
from ai.context_builder import ContextObject

# Configure logging
logger = logging.getLogger(__name__)


class ReasoningType(str, Enum):
    """Enumeration of reasoning types."""
    COMPARISON = "comparison"
    CAUSE_EFFECT = "cause_effect"
    DIAGNOSIS = "diagnosis"
    RECOMMENDATION = "recommendation"
    ANALYTICS = "analytics"
    EXPLANATION = "explanation"
    KNOWLEDGE = "knowledge"
    GENERAL = "general"


class ReasoningStrategy(str, Enum):
    """Enumeration of reasoning strategies."""
    LOOKUP = "lookup"
    ANALYTICAL = "analytical"
    DIAGNOSTIC = "diagnostic"
    EXPLANATORY = "explanatory"
    COMPARATIVE = "comparative"
    RECOMMENDATION = "recommendation"


@dataclass
class ReasoningObject:
    """
    Object representing the AI's reasoning approach.
    
    Defines HOW the AI should think about and structure
    its response to the user's query.
    """
    
    # Core reasoning type
    reasoning_type: str = ReasoningType.GENERAL.value
    
    # Confidence score (0.0 to 1.0)
    confidence: float = 0.0
    
    # Reasoning strategy
    strategy: str = ReasoningStrategy.EXPLANATORY.value
    
    # Step-by-step reasoning guide
    reasoning_steps: List[str] = field(default_factory=list)
    
    # Clarification needs
    requires_clarification: bool = False
    missing_information: List[str] = field(default_factory=list)
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=lambda: {
        "query_indicators": [],
        "intent_based": False,
        "confidence_factors": []
    })


class ReasoningCache:
    """Thread-safe cache for reasoning objects."""
    
    def __init__(self, max_size: int = 200) -> None:
        self._cache: Dict[str, ReasoningObject] = {}
        self._lock: Lock = Lock()
        self._max_size: int = max_size
    
    def get(self, key: str) -> Optional[ReasoningObject]:
        """Get cached reasoning object."""
        with self._lock:
            return self._cache.get(key)
    
    def set(self, key: str, reasoning: ReasoningObject) -> None:
        """Cache reasoning object."""
        with self._lock:
            if len(self._cache) >= self._max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            
            self._cache[key] = reasoning
    
    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        with self._lock:
            return len(self._cache)


class ReasoningEngine:
    """
    Determines the optimal reasoning strategy for AI responses.
    
    Analyzes the user's query and intent to decide HOW
    the AI should structure its thinking process.
    """
    
    _instance: Optional['ReasoningEngine'] = None
    _lock: Lock = Lock()
    
    # Comparison indicators
    COMPARISON_WORDS: List[str] = [
        "difference", "compare", "comparison", "vs", "versus",
        "better", "which is better", "pros and cons",
        "advantages", "disadvantages", "differ", "distinguish",
        "contrast", "similarities", "differences"
    ]
    
    # Cause & effect indicators
    CAUSE_WORDS: List[str] = [
        "why", "cause", "causes", "reason", "reasons",
        "happen", "happens", "occur", "occurs", "lead to",
        "because", "effect", "effects", "result in",
        "due to", "what causes", "what happens"
    ]
    
    # Diagnosis indicators
    DIAGNOSIS_WORDS: List[str] = [
        "problem", "issue", "fault", "damage", "damaged",
        "failure", "failed", "replace", "replacement",
        "repair", "repairing", "unhealthy", "critical",
        "warning", "wear", "crack", "burst", "puncture",
        "broken", "not working", "malfunction", "error",
        "abnormal", "wrong with", "troubleshoot"
    ]
    
    # Recommendation indicators
    RECOMMENDATION_WORDS: List[str] = [
        "recommend", "recommendation", "suggest", "suggestion",
        "best", "should i", "which should", "what should",
        "suitable", "appropriate", "ideal", "optimal",
        "better choice", "right choice"
    ]
    
    # Analytics indicators
    ANALYTICS_WORDS: List[str] = [
        "top", "highest", "lowest", "fleet", "analytics",
        "analysis", "trend", "overview", "summary",
        "report", "statistics", "distribution",
        "average", "total", "count", "percentage",
        "breakdown", "chart", "graph", "dashboard"
    ]
    
    # How-to indicators
    HOW_TO_WORDS: List[str] = [
        "how to", "how do", "steps", "procedure",
        "process", "method", "way to", "guide",
        "instructions", "tutorial", "explain how"
    ]
    
    # Definition indicators
    DEFINITION_WORDS: List[str] = [
        "what is", "define", "meaning", "full form",
        "what does", "what are", "explain",
        "tell me about", "information about"
    ]
    
    def __new__(cls, *args: Any, **kwargs: Any) -> 'ReasoningEngine':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, enable_cache: bool = True, cache_size: int = 200) -> None:
        """Initialize the reasoning engine."""
        if hasattr(self, '_initialized'):
            return
        
        self._initialized: bool = True
        self.cache: ReasoningCache = ReasoningCache(max_size=cache_size)
        self.enable_cache: bool = enable_cache
        
        logger.info("ReasoningEngine initialized")
    
    def determine_reasoning(
        self,
        intent: IntentObject,
        context: Optional[ContextObject] = None
    ) -> ReasoningObject:
        """
        Determine the optimal reasoning strategy.
        
        Args:
            intent: Parsed intent object
            context: Built context object (optional)
            
        Returns:
            ReasoningObject with complete reasoning strategy
        """
        query = context.query if context else ""
        
        # Check cache
        cache_key = self._generate_cache_key(query, intent)
        if self.enable_cache:
            cached_reasoning = self.cache.get(cache_key)
            if cached_reasoning:
                logger.info(f"Cache hit for reasoning: {query[:50]}...")
                return cached_reasoning
        
        # Test each reasoning type
        reasoning_results = [
            self.determine_comparison(query, intent),
            self.determine_cause_effect(query, intent),
            self.determine_diagnosis(query, intent),
            self.determine_recommendation(query, intent),
            self.determine_analytics(query, intent),
            self.determine_explanation(query, intent),
            self.determine_knowledge(query, intent),
        ]
        
        # Select the highest confidence reasoning
        best_reasoning = max(reasoning_results, key=lambda r: r.confidence)
        
        # If no strong match, use general reasoning
        if best_reasoning.confidence < 0.5:
            best_reasoning = self.determine_general(query, intent)
        
        # Detect missing information
        self._detect_missing_information(best_reasoning, intent, context)
        
        # Cache the result
        if self.enable_cache:
            self.cache.set(cache_key, best_reasoning)
        
        # Log the reasoning decision
        logger.info(
            f"Reasoning: {best_reasoning.reasoning_type} "
            f"(confidence: {best_reasoning.confidence:.2f}), "
            f"Strategy: {best_reasoning.strategy}, "
            f"Missing info: {best_reasoning.missing_information}"
        )
        
        return best_reasoning
    
    def determine_comparison(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if comparison reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for comparison
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.COMPARISON_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if matched_words:
            # Higher confidence for explicit comparison words
            strong_indicators = {"compare", "comparison", "vs", "versus", "difference"}
            matches = set(matched_words) & strong_indicators
            confidence = 0.7 + (0.1 * len(matches))
            confidence = min(confidence, 0.95)
        
        # Boost confidence if intent suggests comparison
        if intent.intent_type == "compare":
            confidence = max(confidence, 0.85)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.COMPARISON.value,
            confidence=confidence,
            strategy=ReasoningStrategy.COMPARATIVE.value,
            reasoning_steps=[
                "Identify items being compared",
                "List key characteristics of each item",
                "Compare characteristics side by side",
                "Highlight advantages and disadvantages",
                "Provide balanced conclusion"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": confidence > 0.8,
                "confidence_factors": [
                    f"Matched {len(matched_words)} comparison indicators",
                    f"Intent match: {intent.intent_type == 'compare'}"
                ]
            }
        )
    
    def determine_cause_effect(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if cause-effect reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for cause-effect
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.CAUSE_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if matched_words:
            # "Why" questions are strong indicators
            if "why" in query_lower.split():
                confidence = 0.85
            else:
                confidence = 0.6 + (0.05 * len(matched_words))
                confidence = min(confidence, 0.9)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.CAUSE_EFFECT.value,
            confidence=confidence,
            strategy=ReasoningStrategy.EXPLANATORY.value,
            reasoning_steps=[
                "Identify the phenomenon or event",
                "Determine underlying causes",
                "Explain causal relationships",
                "Describe effects and implications",
                "Suggest preventive measures if applicable"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": False,
                "confidence_factors": [
                    f"Matched {len(matched_words)} cause-effect indicators"
                ]
            }
        )
    
    def determine_diagnosis(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if diagnostic reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for diagnosis
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.DIAGNOSIS_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if matched_words:
            # Higher confidence for problem/fault indicators
            strong_indicators = {"problem", "issue", "fault", "failure", "not working"}
            matches = set(matched_words) & strong_indicators
            confidence = 0.7 + (0.1 * len(matches))
            confidence = min(confidence, 0.95)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.DIAGNOSIS.value,
            confidence=confidence,
            strategy=ReasoningStrategy.DIAGNOSTIC.value,
            reasoning_steps=[
                "Identify symptoms and issues",
                "List possible causes",
                "Eliminate unlikely causes",
                "Identify most probable cause",
                "Recommend diagnostic steps",
                "Suggest solutions or repairs"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": False,
                "confidence_factors": [
                    f"Matched {len(matched_words)} diagnosis indicators"
                ]
            }
        )
    
    def determine_recommendation(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if recommendation reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for recommendation
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.RECOMMENDATION_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if intent.intent_type == "recommendation":
            confidence = 0.9
        elif matched_words:
            confidence = 0.6 + (0.05 * len(matched_words))
            confidence = min(confidence, 0.85)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.RECOMMENDATION.value,
            confidence=confidence,
            strategy=ReasoningStrategy.RECOMMENDATION.value,
            reasoning_steps=[
                "Understand user requirements and constraints",
                "Identify suitable options",
                "Evaluate options against criteria",
                "Compare top candidates",
                "Provide ranked recommendation",
                "Explain reasoning behind recommendation"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": intent.intent_type == "recommendation",
                "confidence_factors": [
                    f"Matched {len(matched_words)} recommendation indicators",
                    f"Intent match: {intent.intent_type == 'recommendation'}"
                ]
            }
        )
    
    def determine_analytics(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if analytical reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for analytics
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.ANALYTICS_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if intent.intent_type in ("analytics", "count_query"):
            confidence = 0.85
        elif matched_words:
            confidence = 0.6 + (0.05 * len(matched_words))
            confidence = min(confidence, 0.9)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.ANALYTICS.value,
            confidence=confidence,
            strategy=ReasoningStrategy.ANALYTICAL.value,
            reasoning_steps=[
                "Define analytical objective",
                "Identify relevant metrics",
                "Process and aggregate data",
                "Identify patterns and trends",
                "Calculate key statistics",
                "Present findings with context"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": intent.intent_type in ("analytics", "count_query"),
                "confidence_factors": [
                    f"Matched {len(matched_words)} analytics indicators",
                    f"Intent match: {intent.intent_type in ('analytics', 'count_query')}"
                ]
            }
        )
    
    def determine_explanation(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if explanatory reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for explanation
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.HOW_TO_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if matched_words:
            confidence = 0.7 + (0.05 * len(matched_words))
            confidence = min(confidence, 0.9)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.EXPLANATION.value,
            confidence=confidence,
            strategy=ReasoningStrategy.EXPLANATORY.value,
            reasoning_steps=[
                "Break down the process into steps",
                "Explain each step clearly",
                "Provide examples if helpful",
                "Highlight important considerations",
                "Summarize key points"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": False,
                "confidence_factors": [
                    f"Matched {len(matched_words)} explanation indicators"
                ]
            }
        )
    
    def determine_knowledge(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine if knowledge retrieval reasoning is needed.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for knowledge
        """
        query_lower = query.lower()
        matched_words = [
            word for word in self.DEFINITION_WORDS
            if word in query_lower
        ]
        
        confidence = 0.0
        if intent.intent_type == "knowledge":
            confidence = 0.85
        elif matched_words:
            confidence = 0.6 + (0.05 * len(matched_words))
            confidence = min(confidence, 0.9)
        
        return ReasoningObject(
            reasoning_type=ReasoningType.KNOWLEDGE.value,
            confidence=confidence,
            strategy=ReasoningStrategy.LOOKUP.value,
            reasoning_steps=[
                "Identify the key concept or term",
                "Retrieve definition and explanation",
                "Provide context and examples",
                "Explain related concepts if relevant",
                "Clarify common misconceptions"
            ],
            metadata={
                "query_indicators": matched_words,
                "intent_based": intent.intent_type == "knowledge",
                "confidence_factors": [
                    f"Matched {len(matched_words)} knowledge indicators",
                    f"Intent match: {intent.intent_type == 'knowledge'}"
                ]
            }
        )
    
    def determine_general(
        self,
        query: str,
        intent: IntentObject
    ) -> ReasoningObject:
        """
        Determine general reasoning approach.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            ReasoningObject for general queries
        """
        return ReasoningObject(
            reasoning_type=ReasoningType.GENERAL.value,
            confidence=0.5,
            strategy=ReasoningStrategy.EXPLANATORY.value,
            reasoning_steps=[
                "Understand the user's question",
                "Identify relevant information",
                "Provide clear and concise answer",
                "Offer additional context if helpful"
            ],
            metadata={
                "query_indicators": [],
                "intent_based": False,
                "confidence_factors": [
                    "No specific reasoning pattern detected",
                    "Using general reasoning approach"
                ]
            }
        )
    
    def _detect_missing_information(
        self,
        reasoning: ReasoningObject,
        intent: IntentObject,
        context: Optional[ContextObject]
    ) -> None:
        """
        Detect missing information that may require clarification.
        
        Args:
            reasoning: Reasoning object to update
            intent: Parsed intent
            context: Built context object
        """
        missing = []
        
        # Check for tyre ID in diagnostic/analytical queries
        if reasoning.reasoning_type in (
            ReasoningType.DIAGNOSIS.value,
            ReasoningType.ANALYTICS.value
        ):
            if not context or not context.tyre_ids:
                # Check if tyre ID might be needed
                query = context.query if context else ""
                has_tyre_reference = any(
                    word in query.lower()
                    for word in ["tyre", "tire", "wheel", "tyre id"]
                )
                
                if has_tyre_reference:
                    missing.append("Tyre ID or specific tyre reference")
        
        # Check for vehicle information
        if reasoning.reasoning_type == ReasoningType.RECOMMENDATION.value:
            query = context.query if context else ""
            has_vehicle_ref = any(
                word in query.lower()
                for word in ["vehicle", "car", "truck", "suv", "bus"]
            )
            
            if not has_vehicle_ref:
                missing.append("Vehicle type or model information")
        
        # Check for time period in analytics
        if reasoning.reasoning_type == ReasoningType.ANALYTICS.value:
            query = context.query if context else ""
            has_time_ref = any(
                word in query.lower()
                for word in ["today", "week", "month", "year", "last", "recent"]
            )
            
            if not has_time_ref:
                missing.append("Time period for analysis")
        
        # Set requires_clarification if important info is missing
        if missing:
            reasoning.requires_clarification = True
            reasoning.missing_information = missing
            logger.info(f"Detected missing information: {missing}")
    
    def _generate_cache_key(
        self,
        query: str,
        intent: IntentObject
    ) -> str:
        """
        Generate a cache key for reasoning.
        
        Args:
            query: User query
            intent: Parsed intent
            
        Returns:
            Cache key string
        """
        key_data = {
            "query": query,
            "intent_type": intent.intent_type if intent else "",
            "route": intent.routing_flags.get("route", "") if intent and hasattr(intent, 'routing_flags') else ""
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def clear_cache(self) -> None:
        """Clear the reasoning cache."""
        self.cache.clear()
        logger.info("Reasoning cache cleared")
    
    def get_cache_size(self) -> int:
        """Get current cache size."""
        return self.cache.size()
    
    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (useful for testing)."""
        with cls._lock:
            cls._instance = None


# Legacy function for backward compatibility
def determine_reasoning(query: str, intent: str) -> str:
    """
    Legacy function maintained for backward compatibility.
    
    Args:
        query: User query
        intent: Intent type string
        
    Returns:
        Reasoning type string
    """
    engine = ReasoningEngine(enable_cache=False)
    intent_obj = IntentObject(
        primary_intent=intent or "unknown",
        secondary_intents=[],
        confidence=1.0,
        matched_keywords=[],
        matched_rules=[],
        entities=[],
        tyre_ids=[],
        routing_flags={"route": intent or "unknown"},
        metadata={},
        clarification_required=False
    )
    context = ContextObject(query=query)
    reasoning = engine.determine_reasoning(intent_obj, context)
    return reasoning.reasoning_type