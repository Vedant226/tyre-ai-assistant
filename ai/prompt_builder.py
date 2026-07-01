"""
Central Prompt Builder

Responsible for generating all prompts
used by the AI Assistant.

Every handler should use this module
instead of writing prompts manually.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import logging
from threading import Lock
import hashlib
import json

from ai.query_understanding import QueryObject
from ai.intent_detection import IntentObject
from ai.context_builder import ContextObject
from ai.reasoning_engine import ReasoningObject, ReasoningType, ReasoningStrategy

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class PromptObject:
    """
    Complete prompt object for AI model consumption.
    
    Contains all components needed for generating
    a well-structured AI response.
    """
    
    # Core prompts
    system_prompt: str = ""
    user_prompt: str = ""
    context_prompt: str = ""
    reasoning_prompt: str = ""
    
    # Final combined prompt
    final_prompt: str = ""
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=lambda: {
        "prompt_type": "",
        "prompt_size": 0,
        "context_sources": [],
        "reasoning_type": "",
        "has_system_prompt": False,
        "has_context": False,
        "has_reasoning": False
    })


class PromptCache:
    """Thread-safe cache for prompt objects."""
    
    def __init__(self, max_size: int = 100) -> None:
        self._cache: Dict[str, PromptObject] = {}
        self._lock: Lock = Lock()
        self._max_size: int = max_size
    
    def get(self, key: str) -> Optional[PromptObject]:
        """Get cached prompt object."""
        with self._lock:
            return self._cache.get(key)
    
    def set(self, key: str, prompt: PromptObject) -> None:
        """Cache prompt object."""
        with self._lock:
            if len(self._cache) >= self._max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
            
            self._cache[key] = prompt
    
    def clear(self) -> None:
        """Clear the cache."""
        with self._lock:
            self._cache.clear()
    
    def size(self) -> int:
        """Get current cache size."""
        with self._lock:
            return len(self._cache)


class PromptBuilder:
    """
    Builds structured prompts for AI model consumption.
    
    Generates prompts tailored to different reasoning types
    and assembles complete prompt objects.
    """
    
    _instance: Optional['PromptBuilder'] = None
    _lock: Lock = Lock()
    
    # Common rules for all prompts
    COMMON_RULES: str = """
You are an expert AI assistant specializing in:

- Tyre Engineering
- Fleet Management
- Vehicle Maintenance
- Automotive Technology
- Mechanical Engineering
- General Science
- Technology
- Programming
- Business
- Education

General Rules

- Always be technically accurate.
- Never invent facts.
- Never invent numbers.
- Never invent database values.
- Never hallucinate.
- If information is unavailable, clearly state it.
- Prefer evidence over assumptions.
- Keep answers well structured.
- Use markdown formatting.
- Explain like an experienced engineer.
- Use examples whenever useful.
- Prefer practical explanations.
- Keep answers concise but informative.
"""
    
    # Prompt type mapping
    PROMPT_BUILDERS: Dict[str, str] = {
        ReasoningType.KNOWLEDGE.value: "build_knowledge_prompt",
        ReasoningType.GENERAL.value: "build_general_prompt",
        ReasoningType.EXPLANATION.value: "build_general_prompt",
        ReasoningType.COMPARISON.value: "build_comparison_prompt",
        ReasoningType.DIAGNOSIS.value: "build_diagnosis_prompt",
        ReasoningType.CAUSE_EFFECT.value: "build_cause_effect_prompt",
        ReasoningType.RECOMMENDATION.value: "build_recommendation_prompt",
        ReasoningType.ANALYTICS.value: "build_analytics_prompt",
    }
    
    def __new__(cls, *args: Any, **kwargs: Any) -> 'PromptBuilder':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self, enable_cache: bool = True, cache_size: int = 100) -> None:
        """Initialize the prompt builder."""
        if hasattr(self, '_initialized'):
            return
        
        self._initialized: bool = True
        self.cache: PromptCache = PromptCache(max_size=cache_size)
        self.enable_cache: bool = enable_cache
        
        logger.info("PromptBuilder initialized")
    
    def build_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> PromptObject:
        """
        Build a complete prompt object.
        
        This is the main public method that assembles
        all prompt components based on reasoning type.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Complete PromptObject
        """
        # Generate cache key
        cache_key = self._generate_cache_key(query, intent, reasoning)
        
        # Check cache
        if self.enable_cache:
            cached_prompt = self.cache.get(cache_key)
            if cached_prompt:
                logger.info(f"Cache hit for prompt: {reasoning.reasoning_type}")
                return cached_prompt
        
        # Build system prompt
        system_prompt = self.build_system_prompt(reasoning)
        
        # Build context prompt
        context_prompt = self._build_context_prompt(context)
        
        # Build reasoning prompt
        reasoning_prompt = self._build_reasoning_prompt(reasoning)
        
        # Build user prompt (use normalized query)
        user_prompt = query.normalized_query
        
        # Get the appropriate builder method
        builder_method_name = self.PROMPT_BUILDERS.get(
            reasoning.reasoning_type,
            "build_general_prompt"
        )
        builder_method = getattr(self, builder_method_name)
        
        # Build specific prompt
        specific_prompt = builder_method(query, intent, context, reasoning)
        
        # Assemble final prompt
        final_prompt = self._assemble_final_prompt(
            system_prompt=system_prompt,
            context_prompt=context_prompt,
            reasoning_prompt=reasoning_prompt,
            specific_prompt=specific_prompt
        )
        
        # Create prompt object
        prompt_object = PromptObject(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            context_prompt=context_prompt,
            reasoning_prompt=reasoning_prompt,
            final_prompt=final_prompt,
            metadata={
                "prompt_type": reasoning.reasoning_type,
                "prompt_size": len(final_prompt),
                "context_sources": [k for k, v in context.sources.items() if v],
                "reasoning_type": reasoning.reasoning_type,
                "has_system_prompt": bool(system_prompt),
                "has_context": bool(context_prompt),
                "has_reasoning": bool(reasoning_prompt)
            }
        )
        
        # Cache the prompt
        if self.enable_cache:
            self.cache.set(cache_key, prompt_object)
        
        # Log prompt details
        logger.info(
            f"Built prompt: type={reasoning.reasoning_type}, "
            f"size={prompt_object.metadata['prompt_size']}, "
            f"sources={prompt_object.metadata['context_sources']}"
        )
        
        return prompt_object
    
    def build_system_prompt(self, reasoning: ReasoningObject) -> str:
        """
        Build the system prompt with role and rules.
        
        Args:
            reasoning: Reasoning object
            
        Returns:
            System prompt string
        """
        return self.COMMON_RULES.strip()
    
    def build_general_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a general-purpose prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            General prompt string
        """
        return f"""
Question

{query.normalized_query}

Instructions

- Answer clearly.
- Explain step by step.
- Use examples.
- Avoid unnecessary filler.
- Admit uncertainty if needed.

Response Format

## 🔍 Explanation

## 📌 Key Points

## 💡 Practical Insight
"""
    
    def build_knowledge_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a knowledge retrieval prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Knowledge prompt string
        """
        return f"""
You are a senior tyre engineer.

=========================
User Question
=========================

{query.normalized_query}

Instructions

- Use glossary first.
- Use RAG as supporting evidence.
- Explain relationships.
- Explain concepts.
- Give practical fleet examples.
- Never contradict glossary.
- If glossary is insufficient,
  use engineering knowledge.

Response Format

## 🔍 Explanation

## 📌 Key Points

## 💡 Practical Insight
"""
    
    def build_comparison_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a comparison prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Comparison prompt string
        """
        return f"""
You are an experienced tyre engineer.

Question

{query.normalized_query}

Instructions

- Compare objectively.
- Explain similarities.
- Explain differences.
- Mention advantages.
- Mention disadvantages.
- Recommend best use cases.

Response Format

## Overview

## Comparison Table

## Advantages

## Disadvantages

## Best Use Case

## Final Recommendation
"""
    
    def build_diagnosis_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a diagnosis prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Diagnosis prompt string
        """
        return f"""
You are a fleet maintenance engineer.

Question

{query.normalized_query}

Instructions

- Diagnose logically.
- Never guess missing values.
- Mention possible causes.
- Suggest inspections.
- Suggest corrective actions.
- Prioritize safety.

Response Format

## Possible Causes

## Inspection Steps

## Recommendation

## Priority
"""
    
    def build_cause_effect_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a cause and effect prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Cause-effect prompt string
        """
        return f"""
You are a senior tyre engineer and technical educator.

=========================
Question
=========================

{query.normalized_query}

Instructions

- Explain the root cause.
- Explain why it happens.
- Explain the chain of events.
- Explain consequences.
- Explain prevention.
- Use practical engineering examples.
- Avoid unnecessary theory.

Response Format

## 🔍 Root Cause

## ⚙️ How It Happens

## 🚨 Effects

## ✅ Prevention

## 💡 Practical Example
"""
    
    def build_recommendation_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build a recommendation prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Recommendation prompt string
        """
        return f"""
You are a fleet tyre consultant.

=========================
Question
=========================

{query.normalized_query}

Instructions

- Recommend the safest option.
- Explain your reasoning.
- Mention trade-offs.
- Prioritize safety.
- Mention operational impact.

Response Format

## ✅ Recommendation

## 📌 Why

## 👍 Benefits

## ⚠️ Risks

## 🚀 Next Steps
"""
    
    def build_analytics_prompt(
        self,
        query: QueryObject,
        intent: IntentObject,
        context: ContextObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Build an analytics prompt.
        
        Args:
            query: Query object
            intent: Intent object
            context: Context object
            reasoning: Reasoning object
            
        Returns:
            Analytics prompt string
        """
        return f"""
You are a fleet analytics expert.

=========================
Question
=========================

{query.normalized_query}

Instructions

- Use ONLY database information.
- Never invent values.
- Never estimate missing data.
- Summarize clearly.
- Highlight important findings.
- Mention risks.
- Suggest actions.

Response Format

## 📊 Summary

## 📈 Key Findings

## ⚠️ Risks

## 💡 Recommendations
"""
    
    def _build_context_prompt(self, context: ContextObject) -> str:
        """
        Build context section of the prompt.
        
        Automatically includes all available context sources.
        
        Args:
            context: Context object
            
        Returns:
            Formatted context string
        """
        sections = []
        
        if context.sources.get("conversation") and context.conversation:
            sections.append(f"""
=========================
Conversation
=========================

{context.conversation}
""")
        
        if context.sources.get("glossary") and context.glossary:
            sections.append(f"""
=========================
Glossary
=========================

{context.glossary}
""")
        
        if context.sources.get("rag") and context.rag:
            sections.append(f"""
=========================
Knowledge Base
=========================

{context.rag}
""")
        
        if context.sources.get("database") and context.database:
            sections.append(f"""
=========================
Database
=========================

{context.database}
""")
        
        if context.sources.get("analytics") and context.analytics:
            sections.append(f"""
=========================
Analytics
=========================

{context.analytics}
""")
        
        if context.sources.get("rules") and context.rules:
            sections.append(f"""
=========================
Business Rules
=========================

{context.rules}
""")
        
        return "\n".join(sections)
    
    def _build_reasoning_prompt(self, reasoning: ReasoningObject) -> str:
        """
        Build reasoning section of the prompt.
        
        Includes reasoning strategy, steps, and missing information.
        
        Args:
            reasoning: Reasoning object
            
        Returns:
            Formatted reasoning string
        """
        sections = []
        
        # Add reasoning type and strategy
        sections.append(f"""
=========================
Reasoning Approach
=========================

Type: {reasoning.reasoning_type}
Strategy: {reasoning.strategy}
Confidence: {reasoning.confidence:.2f}
""")
        
        # Add reasoning steps if available
        if reasoning.reasoning_steps:
            steps_text = "\n".join(
                f"{i+1}. {step}"
                for i, step in enumerate(reasoning.reasoning_steps)
            )
            sections.append(f"""
Reasoning Steps:
{steps_text}
""")
        
        # Add missing information if any
        if reasoning.missing_information:
            missing_text = "\n".join(
                f"- {info}"
                for info in reasoning.missing_information
            )
            sections.append(f"""
⚠️ Missing Information:
{missing_text}

Please address these gaps in your response.
""")
        
        return "\n".join(sections)
    
    def _assemble_final_prompt(
        self,
        system_prompt: str,
        context_prompt: str,
        reasoning_prompt: str,
        specific_prompt: str
    ) -> str:
        """
        Assemble all prompt components in correct order.
        
        Order:
        1. System Prompt
        2. Context
        3. Reasoning
        4. Specific Instructions
        
        Args:
            system_prompt: System prompt
            context_prompt: Context prompt
            reasoning_prompt: Reasoning prompt
            specific_prompt: Type-specific prompt
            
        Returns:
            Complete final prompt string
        """
        components = [
            system_prompt,
            context_prompt,
            reasoning_prompt,
            specific_prompt
        ]
        
        return "\n\n".join(filter(None, components))
    
    def _generate_cache_key(
        self,
        query: QueryObject,
        intent: IntentObject,
        reasoning: ReasoningObject
    ) -> str:
        """
        Generate a cache key for the prompt.
        
        Args:
            query: Query object
            intent: Intent object
            reasoning: Reasoning object
            
        Returns:
            Cache key string
        """
        key_data = {
            "query": query.normalized_query,
            "intent_type": intent.intent_type if intent else "",
            "reasoning_type": reasoning.reasoning_type,
            "reasoning_strategy": reasoning.strategy
        }
        
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def clear_cache(self) -> None:
        """Clear the prompt cache."""
        self.cache.clear()
        logger.info("Prompt cache cleared")
    
    def get_cache_size(self) -> int:
        """Get current cache size."""
        return self.cache.size()
    
    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (useful for testing)."""
        with cls._lock:
            cls._instance = None


# Legacy function for backward compatibility
def build_prompt(prompt_type: str, context: Dict) -> str:
    """
    Legacy function maintained for backward compatibility.
    
    Args:
        prompt_type: Type of prompt to build
        context: Context dictionary
        
    Returns:
        Prompt string
    """
    builder = PromptBuilder(enable_cache=False)
    
    # Create minimal objects with correct fields
    query = QueryObject(
        original_query=context.get("query", ""),
        normalized_query=context.get("query", ""),
        language="en",
        entities=[],
        tyre_ids=[],
        is_follow_up=False
    )
    
    # FIXED: use new constructor
    intent = IntentObject(
        primary_intent=prompt_type,
        secondary_intents=[],
        confidence=0.8,
        matched_keywords=[],
        matched_rules=[],
        entities=[],
        tyre_ids=[],
        routing_flags={"route": prompt_type},
        metadata={},
        clarification_required=False
    )
    
    context_obj = ContextObject(
        query=context.get("query", ""),
        conversation=context.get("conversation", ""),
        glossary=context.get("glossary", ""),
        rag=context.get("rag", ""),
        database=context.get("database", "")
    )
    
    reasoning = ReasoningObject(
        reasoning_type=prompt_type,
        confidence=0.8,
        strategy="explanatory",
        reasoning_steps=[],
        requires_clarification=False,
        missing_information=[],
        metadata={}
    )
    
    prompt_obj = builder.build_prompt(query, intent, context_obj, reasoning)
    return prompt_obj.final_prompt