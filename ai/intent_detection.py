"""
Intent Detection Engine (v5 - Production Optimized)
"""

import json
import logging
import threading
from collections import Counter
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from ai.query_understanding import QueryObject

@dataclass
class IntentObject:
    primary_intent: str
    secondary_intents: List[str]
    confidence: float
    matched_keywords: List[str]
    matched_rules: List[str]
    entities: List[str]
    tyre_ids: List[str]
    routing_flags: Dict[str, Any]
    metadata: Dict[str, Any]
    clarification_required: bool = False

    @property
    def intent_type(self) -> str:
        """Backward compatibility alias for primary_intent."""
        return self.primary_intent

class IntentDetectionEngine:
    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(IntentDetectionEngine, cls).__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized: return
        
        self.logger = logging.getLogger(__name__)
        self.dict_path = Path(__file__).parent.parent / "knowledge_base" / "intent_dictionary.json"
        
        # State Management
        self.intents: Dict[str, Dict] = {}
        self._query_cache: Dict[str, IntentObject] = {}
        self.stats = Counter({"queries_processed": 0, "intents_detected": 0})
        
        self.reload_dictionary()
        self._initialized = True

    def reload_dictionary(self) -> None:
        """Loads and validates JSON dictionary with schema enforcement."""
        try:
            with open(self.dict_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # Simple schema validation
            validated_intents = {}
            for name, details in data.items():
                if self._is_valid_intent(name, details):
                    validated_intents[name] = details
            
            self.intents = validated_intents
            self.logger.info(f"Loaded {len(self.intents)} valid intents.")
        except Exception as e:
            self.logger.error(f"Dictionary load failed: {e}")

    def _is_valid_intent(self, name: str, details: Dict) -> bool:
        required = ["keywords", "verbs", "route", "priority"]
        return all(key in details for key in required)

    def _get_weighted_score(self, intent_data: Dict, words: List[str]) -> Tuple[float, List[str]]:
        """Calculates score: Verbs (weight 2.0) + Keywords (weight 1.0)."""
        score = 0.0
        matches = []
        
        # Weighted Verb Matching
        verbs = set(intent_data.get("verbs", []))
        verb_matches = verbs.intersection(words)
        score += len(verb_matches) * 2.0
        matches.extend(list(verb_matches))
        
        # Keyword Matching
        keywords = set(intent_data.get("keywords", []))
        key_matches = keywords.intersection(words)
        score += len(key_matches) * 1.0
        matches.extend(list(key_matches))
        
        return score, matches

    def _apply_rules(self, intent_name: str, query: QueryObject) -> List[str]:
        """Applies business rules for boosting confidence/intent."""
        rules = []
        # Rule: If Query has tyre_ids and intent is 'lookup', apply strong boost
        if query.tyre_ids and intent_name == "lookup":
            rules.append("rule_tyre_lookup_boost")
        return rules

    def detect_intent(self, query: QueryObject) -> IntentObject:
        """Performs multi-intent detection with ranking and rule-based resolution."""
        # 1. Check Cache
        if query.normalized_query in self._query_cache:
            return self._query_cache[query.normalized_query]

        self.stats["queries_processed"] += 1
        words = query.normalized_query.split()
        results = []

        # 2. Score All Intents
        for name, data in self.intents.items():
            if not data.get("enabled", True): continue
            
            score, matches = self._get_weighted_score(data, words)
            rules = self._apply_rules(name, query)
            
            # Apply Boosts
            if rules: score *= 1.5
            
            if score > 0 or name == "unknown":
                results.append({
                    "name": name, "score": score, "matches": matches, 
                    "rules": rules, "data": data
                })

        # 3. Sort/Rank
        results.sort(key=lambda x: (-x["score"], x["data"]["priority"]))
        
        # 4. Build Output
        primary = results[0]
        self.stats["intents_detected"] += 1
        
        intent_obj = IntentObject(
            primary_intent=primary["name"],
            secondary_intents=[r["name"] for r in results[1:3]],
            confidence=min(primary["score"] / 5.0, 1.0), # Normalize
            matched_keywords=primary["matches"],
            matched_rules=primary["rules"],
            entities=query.entities,
            tyre_ids=query.tyre_ids,
            routing_flags={
                "route": primary["data"].get("route"),
                "response_type": primary["data"].get("response_type")
            },
            metadata={"priority": primary["data"]["priority"]}
        )

        # 5. Cache and Return
        self._query_cache[query.normalized_query] = intent_obj
        return intent_obj