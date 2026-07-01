"""
Context Router

Decides which context sources are required
for answering the user's question.

It DOES NOT retrieve any data.

It only decides what is needed.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any
import logging
from collections import defaultdict
from threading import Lock
import json
from pathlib import Path

# Import IntentObject from intent detection module
from ai.intent_detection import IntentObject

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class ContextRoute:
    """Route configuration for context sources."""
    database: bool = False
    rag: bool = False
    glossary: bool = False
    analytics: bool = False
    reasoning: bool = False
    conversation: bool = True
    clarification: bool = False
    route_name: str = "unknown"


class RouteStatistics:
    """Track routing statistics."""
    
    def __init__(self) -> None:
        self.total_routes: int = 0
        self.database_routes: int = 0
        self.rag_routes: int = 0
        self.hybrid_routes: int = 0
        self.clarifications: int = 0
        self.route_counts: Dict[str, int] = defaultdict(int)
        self._lock: Lock = Lock()
    
    def record_route(self, route: ContextRoute) -> None:
        """Record statistics for a route."""
        with self._lock:
            self.total_routes += 1
            
            if route.database:
                self.database_routes += 1
            if route.rag:
                self.rag_routes += 1
            if route.database and (route.rag or route.reasoning):
                self.hybrid_routes += 1
            if route.clarification:
                self.clarifications += 1
            
            self.route_counts[route.route_name] += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get statistics summary."""
        with self._lock:
            return {
                "total_routes": self.total_routes,
                "database_routes": self.database_routes,
                "rag_routes": self.rag_routes,
                "hybrid_routes": self.hybrid_routes,
                "clarifications": self.clarifications,
                "route_counts": dict(self.route_counts)
            }


class ContextRouter:
    """
    Routes user queries to appropriate context sources
    based on intent analysis.
    
    Singleton pattern ensures single instance across application.
    """
    
    _instance: Optional['ContextRouter'] = None
    _lock: Lock = Lock()
    
    def __new__(cls, *args: Any, **kwargs: Any) -> 'ContextRouter':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, enable_cache: bool = True, config_path: Optional[str] = None) -> None:
        """
        Initialize the context router.
        
        Args:
            enable_cache: Whether to cache routing decisions
            config_path: Path to route configuration JSON file
        """
        # Prevent re-initialization
        if hasattr(self, '_initialized'):
            return
            
        self._initialized: bool = True
        self.route_cache: Dict[str, ContextRoute] = {}
        self.enable_cache: bool = enable_cache
        self.statistics: RouteStatistics = RouteStatistics()
        self._cache_lock: Lock = Lock()
        
        # Load route configurations from JSON
        self.route_configs: Dict[str, Dict[str, Any]] = self._load_route_configs(config_path)
        
        logger.info("ContextRouter initialized")
    
    def _load_route_configs(self, config_path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
        """
        Load route configurations from JSON file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Dictionary of route configurations
        """
        if config_path is None:
            config_path = Path("knowledge_base/context_routes.json")
        
        try:
            with open(config_path, 'r') as f:
                configs = json.load(f)
                logger.info(f"Loaded route configs from {config_path}")
                return configs.get("routes", {})
        except FileNotFoundError:
            logger.warning(f"Route config file not found: {config_path}. Using empty configs.")
            return {}
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in route config file: {e}")
            return {}
    
    def determine_context_requirements(self, intent: IntentObject) -> ContextRoute:
        """
        Determine which context sources should be loaded based on intent.
        
        Args:
            intent: Parsed intent object containing routing information
            
        Returns:
            ContextRoute object specifying required context sources
            
        Raises:
            ValueError: If intent is invalid
        """
        if not intent or not intent.intent_type:
            raise ValueError("Invalid intent object")
        
        # Check cache first
        if self.enable_cache:
            with self._cache_lock:
                if intent.intent_type in self.route_cache:
                    logger.info(f"Cache hit for intent: {intent.intent_type}")
                    return self.route_cache[intent.intent_type]
        
        # Extract route from routing flags
        route_type: str = self._extract_route(intent)
        
        # Build context route based on route type
        context_route: ContextRoute = self._build_route(route_type, intent)
        
        # Always enable conversation context
        context_route.conversation = True
        
        # Cache the result
        if self.enable_cache:
            with self._cache_lock:
                self.route_cache[intent.intent_type] = context_route
        
        # Record statistics
        self.statistics.record_route(context_route)
        
        # Log routing decision
        logger.info(
            f"Intent: {intent.intent_type}, "
            f"Route: {context_route.route_name}, "
            f"Database: {context_route.database}, "
            f"RAG: {context_route.rag}, "
            f"Reasoning: {context_route.reasoning}"
        )
        
        return context_route
    
    def _extract_route(self, intent: IntentObject) -> str:
        """
        Extract route type from intent's routing flags.
        
        Args:
            intent: Parsed intent object
            
        Returns:
            Route type string
        """
        if hasattr(intent, 'routing_flags') and intent.routing_flags:
            return intent.routing_flags.get("route", "unknown")
        return "unknown"
    
    def _build_route(self, route_type: str, intent: IntentObject) -> ContextRoute:
        """
        Build context route based on route type and intent details.
        
        Args:
            route_type: Type of route to build
            intent: Parsed intent object
            
        Returns:
            Configured ContextRoute object
        """
        # Handle unknown intents
        if route_type == "unknown":
            return ContextRoute(
                clarification=True,
                route_name="unknown"
            )
        
        # Handle hybrid routes
        if route_type == "hybrid":
            return self._build_hybrid_route(intent)
        
        # Get route config from loaded configurations
        route_config: Dict[str, Any] = self.route_configs.get(route_type, {})
        
        # Create route from config
        return ContextRoute(
            database=route_config.get("database", False),
            rag=route_config.get("rag", False),
            glossary=route_config.get("glossary", False),
            analytics=route_config.get("analytics", False),
            reasoning=route_config.get("reasoning", False),
            route_name=route_config.get("route_name", route_type)
        )
    
    def _build_hybrid_route(self, intent: IntentObject) -> ContextRoute:
        """
        Build a hybrid route combining multiple context sources.
        Reads hybrid configuration from intent.routing_flags.
        
        Args:
            intent: Parsed intent object with hybrid configuration
            
        Returns:
            ContextRoute with hybrid configuration
        """
        # Check routing flags for hybrid configuration
        if hasattr(intent, 'routing_flags') and intent.routing_flags:
            hybrid_config: Dict[str, bool] = intent.routing_flags.get("hybrid_components", {})
            
            if hybrid_config:
                return ContextRoute(
                    database=hybrid_config.get("database", False),
                    rag=hybrid_config.get("rag", False),
                    glossary=hybrid_config.get("glossary", False),
                    analytics=hybrid_config.get("analytics", False),
                    reasoning=hybrid_config.get("reasoning", False),
                    route_name="hybrid"
                )
        
        # Fallback: read from route configs
        hybrid_defaults: Dict[str, Any] = self.route_configs.get("hybrid", {})
        if hybrid_defaults:
            return ContextRoute(
                database=hybrid_defaults.get("database", False),
                rag=hybrid_defaults.get("rag", False),
                glossary=hybrid_defaults.get("glossary", False),
                analytics=hybrid_defaults.get("analytics", False),
                reasoning=hybrid_defaults.get("reasoning", False),
                route_name="hybrid"
            )
        
        # Last resort default: database + RAG
        logger.warning("No hybrid configuration found, using default: database + RAG")
        return ContextRoute(
            database=True,
            rag=True,
            glossary=True,
            route_name="hybrid"
        )
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get routing statistics."""
        return self.statistics.get_summary()
    
    def clear_cache(self) -> None:
        """Clear the route cache."""
        with self._cache_lock:
            self.route_cache.clear()
            logger.info("Route cache cleared")
    
    def get_cache_size(self) -> int:
        """Get current cache size."""
        with self._cache_lock:
            return len(self.route_cache)
    
    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (useful for testing)."""
        with cls._lock:
            cls._instance = None