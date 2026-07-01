"""
Central Context Builder
...
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
import time
from threading import Lock
from datetime import datetime
import hashlib
import json

from ai.intent_detection import IntentObject
from ai.context_router import ContextRoute
from tyre_glossary import TYRE_GLOSSARY
from rag_engine import search_knowledge

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class ContextObject:
    """Unified context object for AI model consumption."""
    
    # User Request
    query: str
    intent: Optional[IntentObject] = None
    tyre_ids: List[int] = field(default_factory=list)
    
    # Knowledge Sources
    conversation: str = ""
    glossary: str = ""
    rag: str = ""
    database: str = ""
    analytics: str = ""
    rules: str = ""
    
    # Source Tracking
    sources: Dict[str, bool] = field(default_factory=lambda: {
        "conversation": False,
        "glossary": False,
        "rag": False,
        "database": False,
        "analytics": False,
        "rules": False
    })
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=lambda: {
        "timestamp": "",
        "query_length": 0,
        "execution_time_ms": 0,
        "has_tyre_ids": False,
        "intent_type": ""
    })


class ContextCache:
    """Thread-safe cache for context objects."""
    
    def __init__(self, max_size: int = 100) -> None:
        self._cache: Dict[str, ContextObject] = {}
        self._lock: Lock = Lock()
        self._max_size: int = max_size
    
    def get(self, key: str) -> Optional[ContextObject]:
        """Get cached context object."""
        with self._lock:
            return self._cache.get(key)
    
    def set(self, key: str, context: ContextObject) -> None:
        """Cache context object."""
        with self._lock:
            # Simple LRU-like behavior: remove oldest if at capacity
            if len(self._cache) >= self._max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            
            self._cache[key] = context
    
    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        with self._lock:
            return len(self._cache)


class ContextBuilder:
    """
    Builds unified context from multiple knowledge sources.
    
    Collects and merges context from conversation history,
    glossary, RAG, database, analytics, and business rules.
    """
    
    _instance: Optional['ContextBuilder'] = None
    _lock: Lock = Lock()
    
    def __new__(cls, *args: Any, **kwargs: Any) -> 'ContextBuilder':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, enable_cache: bool = True, cache_size: int = 100) -> None:
        """Initialize the context builder."""
        if hasattr(self, '_initialized'):
            return
        
        self._initialized: bool = True
        self.cache: ContextCache = ContextCache(max_size=cache_size)
        self.enable_cache: bool = enable_cache
        
        logger.info("ContextBuilder initialized")
    
    def build_context(
        self,
        query: str,
        intent: IntentObject,
        route: ContextRoute,
        conversation_context: str = "",
        database_context: str = "",
        analytics_context: str = "",
        tyre_ids: Optional[List[int]] = None,
    ) -> ContextObject:
        """
        Build a unified AI context based on routing decisions.
        
        Args:
            query: User query string
            intent: Parsed intent object
            route: Context routing decisions
            conversation_context: Pre-loaded conversation context
            database_context: Pre-loaded database context
            analytics_context: Pre-loaded analytics context
            tyre_ids: List of tyre IDs if applicable
            
        Returns:
            Complete ContextObject with all required sources
        """
        start_time = time.time()
        
        # Check cache
        cache_key = self._generate_cache_key(query, intent)
        if self.enable_cache:
            cached_context = self.cache.get(cache_key)
            if cached_context:
                logger.info(f"Cache hit for query: {query[:50]}...")
                return cached_context
        
        # Initialize context object
        context = ContextObject(
            query=query,
            intent=intent,
            tyre_ids=tyre_ids or []
        )
        
        # Extract context based on route decisions
        if route.glossary:
            logger.info("Extracting glossary context")
            context.glossary = self.extract_glossary(query)
            context.sources["glossary"] = bool(context.glossary)
        
        if route.rag:
            logger.info("Extracting RAG context")
            context.rag = self.extract_rag(query)
            context.sources["rag"] = bool(context.rag)
        
        if route.conversation:
            logger.info("Extracting conversation context")
            context.conversation = self.extract_conversation(conversation_context)
            context.sources["conversation"] = bool(context.conversation)
        
        if route.database:
            logger.info("Extracting database context")
            context.database = self.extract_database(database_context)
            context.sources["database"] = bool(context.database)
        
        if route.analytics:
            logger.info("Extracting analytics context")
            context.analytics = self.extract_analytics(analytics_context, query)
            context.sources["analytics"] = bool(context.analytics)
        
        # Always extract business rules (if applicable)
        logger.info("Extracting business rules")
        context.rules = self.extract_business_rules(query, intent)
        context.sources["rules"] = bool(context.rules)
        
        # Calculate metadata
        execution_time = (time.time() - start_time) * 1000  # Convert to ms
        context.metadata = self._build_metadata(query, intent, tyre_ids, execution_time)
        
        # Cache the result
        if self.enable_cache:
            self.cache.set(cache_key, context)
        
        # Log loaded sources
        loaded_sources = [k for k, v in context.sources.items() if v]
        logger.info(
            f"Context built in {execution_time:.2f}ms. "
            f"Loaded sources: {', '.join(loaded_sources)}"
        )
        
        return context
    
    def extract_glossary(self, query: str) -> str:
        """
        Search glossary terms inside the user query.
        
        Args:
            query: User query string
            
        Returns:
            Formatted glossary context string
        """
        query_lower = query.lower()
        contexts = []
        
        for term, info in TYRE_GLOSSARY.items():
            if term.lower() in query_lower:
                definition = info.get("definition", "")
                importance = info.get("importance", "")
                
                contexts.append(
                    f"Term: {term}\n"
                    f"Definition: {definition}\n"
                    f"Importance: {importance}"
                )
        
        result = "\n\n".join(contexts)
        
        if result:
            logger.debug(f"Glossary terms found: {len(contexts)}")
        else:
            logger.debug("No glossary terms found in query")
        
        return result
    
    def extract_rag(self, query: str) -> str:
        """
        Retrieve relevant knowledge from PDFs/RAG engine.
        
        Args:
            query: User query string
            
        Returns:
            RAG context string
        """
        try:
            context = search_knowledge(query)
            
            if not context or context.startswith("No reliable"):
                logger.debug("No RAG context found")
                return ""
            
            logger.debug(f"RAG context retrieved: {len(context)} chars")
            return context
            
        except Exception as e:
            logger.error(f"RAG extraction failed: {e}")
            return ""
    
    def extract_conversation(self, conversation: str = "") -> str:
        """
        Extract relevant conversation history.
        
        Args:
            conversation: Pre-formatted conversation context
            
        Returns:
            Conversation context string
        """
        if conversation:
            logger.debug(f"Conversation context: {len(conversation)} chars")
        return conversation
    
    def extract_database(self, database: str = "") -> str:
        """
        Extract database query results.
        
        Args:
            database: Pre-formatted database context
            
        Returns:
            Database context string
        """
        if database:
            logger.debug(f"Database context: {len(database)} chars")
        return database
    
    def extract_analytics(self, analytics: str = "", query: str = "") -> str:
        """
        Extract analytics and dashboard data.
        
        Placeholder for future analytics engine integration.
        
        Args:
            analytics: Pre-formatted analytics context
            query: User query for context
            
        Returns:
            Analytics context string
        """
        if analytics:
            logger.debug(f"Analytics context: {len(analytics)} chars")
            return analytics
        
        # Placeholder for future analytics extraction
        logger.debug("Analytics extraction placeholder - no data loaded")
        return ""
    
    def extract_business_rules(self, query: str, intent: IntentObject) -> str:
        """
        Extract applicable business rules.
        
        Placeholder for future rule engine integration.
        
        Args:
            query: User query string
            intent: Parsed intent object
            
        Returns:
            Business rules context string
        """
        # Placeholder for future business rules engine
        logger.debug("Business rules extraction placeholder - no data loaded")
        return ""
    
    def _build_metadata(
        self,
        query: str,
        intent: IntentObject,
        tyre_ids: Optional[List[int]],
        execution_time: float
    ) -> Dict[str, Any]:
        """
        Build metadata for the context object.
        
        Args:
            query: User query string
            intent: Parsed intent object
            tyre_ids: List of tyre IDs
            execution_time: Context building execution time in ms
            
        Returns:
            Metadata dictionary
        """
        return {
            "timestamp": datetime.utcnow().isoformat(),
            "query_length": len(query),
            "execution_time_ms": round(execution_time, 2),
            "has_tyre_ids": bool(tyre_ids),
            "intent_type": intent.intent_type if intent else "unknown",
            "route_name": intent.routing_flags.get("route", "unknown") if intent and hasattr(intent, 'routing_flags') else "unknown"
        }
    
    def _generate_cache_key(self, query: str, intent: IntentObject) -> str:
        """
        Generate a cache key for the context.
        
        Args:
            query: User query string
            intent: Parsed intent object
            
        Returns:
            Cache key string
        """
        # Create a hash of query and intent for caching
        key_data = {
            "query": query,
            "intent_type": intent.intent_type if intent else "",
            "route": intent.routing_flags.get("route", "") if intent and hasattr(intent, 'routing_flags') else ""
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def clear_cache(self) -> None:
        """Clear the context cache."""
        self.cache.clear()
        logger.info("Context cache cleared")
    
    def get_cache_size(self) -> int:
        """Get current cache size."""
        return self.cache.size()
    
    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (useful for testing)."""
        with cls._lock:
            cls._instance = None


# Legacy function for backward compatibility
def build_context(
    query: str,
    intent: Optional[str] = None,
    tyre_id: Optional[int] = None,
    conversation_context: str = "",
    glossary_context: str = "",
    rag_context: str = "",
    database_context: str = "",
) -> Dict[str, Any]:
    """
    Legacy function maintained for backward compatibility.
    
    Args:
        query: User query string
        intent: Intent type string
        tyre_id: Single tyre ID
        conversation_context: Conversation context
        glossary_context: Glossary context
        rag_context: RAG context
        database_context: Database context
        
    Returns:
        Dictionary context object
    """
    from ai.context_router import ContextRouter
    
    # FIXED: use new constructor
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
    
    router = ContextRouter()
    route = router.determine_context_requirements(intent_obj)
    
    builder = ContextBuilder()
    
    tyre_ids = [tyre_id] if tyre_id is not None else []
    
    context_obj = builder.build_context(
        query=query,
        intent=intent_obj,
        route=route,
        conversation_context=conversation_context,
        database_context=database_context,
        tyre_ids=tyre_ids
    )
    
    # Convert ContextObject to dictionary for backward compatibility
    return {
        "query": context_obj.query,
        "intent": intent,
        "tyre_id": tyre_id,
        "conversation": context_obj.conversation,
        "glossary": context_obj.glossary,
        "rag": context_obj.rag,
        "database": context_obj.database,
        "rules": context_obj.rules,
        "analytics": context_obj.analytics,
        "memory": "",
        "sources": context_obj.sources,
        "metadata": context_obj.metadata
    }