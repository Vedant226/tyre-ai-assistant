"""
Response Formatter

Formats the raw LLM response before sending it
to the Streamlit UI.
"""

import time
import re
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any

from ai.ai_client import LLMResponse
from ai.intent_detection import IntentObject
from ai.reasoning_engine import ReasoningObject, ReasoningType

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class FormattedResponse:
    """Structured response ready for UI presentation."""
    response: str = ""
    success: bool = False
    error: Optional[str] = None
    markdown: str = ""
    response_type: str = "general"
    warnings: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=lambda: {
        "timestamp": "",
        "response_length": 0,
        "formatting_time_ms": 0.0,
        "model_name": "",
        "cached": False
    })


class ResponseFormatter:
    """
    Formats raw LLM output into a polished, UI-ready response.

    Implements singleton pattern and thread-safe caching.
    """

    _instance: Optional['ResponseFormatter'] = None
    _lock: threading.Lock = threading.Lock()

    # Warning keywords that might appear in tyre-related responses
    WARNING_KEYWORDS: List[str] = [
        "warning", "caution", "danger", "critical", "urgent",
        "immediately", "safety hazard", "do not use", "replace now",
        "severe", "risk of", "failure imminent"
    ]

    # Suggestion patterns to extract or generate follow-ups
    SUGGESTION_PATTERNS: List[str] = [
        r"(?i)(?:you should|we recommend|consider)\s(.*?)(?:\.|$)",
        r"(?i)next steps?:?\s*(.*?)(?:\.|$)",
        r"(?i)follow[- ]?up:?\s*(.*?)(?:\.|$)"
    ]

    def __new__(cls, *args: Any, **kwargs: Any) -> 'ResponseFormatter':
        """Ensure singleton instance."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self, enable_cache: bool = True, max_cache_size: int = 200) -> None:
        """Initialize the formatter."""
        if hasattr(self, '_initialized'):
            return

        self._initialized: bool = True
        self.enable_cache: bool = enable_cache
        self.max_cache_size: int = max_cache_size

        # Thread-safe OrderedDict cache (FIFO eviction)
        self._cache: OrderedDict[str, FormattedResponse] = OrderedDict()
        self._cache_lock: threading.Lock = threading.Lock()

        logger.info(f"ResponseFormatter initialized (cache={'on' if enable_cache else 'off'})")

    def format_response(
        self,
        llm_response: LLMResponse,
        intent: Optional[IntentObject] = None,
        reasoning: Optional[ReasoningObject] = None
    ) -> FormattedResponse:
        """
        Main entry point: format an LLM response into UI-ready output.

        Args:
            llm_response: Raw LLM response object.
            intent: Detected user intent.
            reasoning: Determined reasoning strategy.

        Returns:
            FormattedResponse with cleaned text, warnings, suggestions, etc.
        """
        start_time = time.perf_counter()

        # Check cache
        cache_key = self._generate_cache_key(llm_response, intent, reasoning)
        if self.enable_cache:
            with self._cache_lock:
                if cache_key in self._cache:
                    cached = self._cache[cache_key]
                    cached.metadata["cached"] = True
                    logger.info("Cache hit for formatted response")
                    return cached

        # Handle errors from LLM
        if not llm_response.success:
            formatted = self._handle_error(llm_response)
            formatted.metadata["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            formatted.metadata["formatting_time_ms"] = (time.perf_counter() - start_time) * 1000
            if self.enable_cache:
                self._cache_response(cache_key, formatted)
            return formatted

        raw_text = llm_response.response

        # Step-by-step formatting
        cleaned = self.clean_response(raw_text)
        response_type = self.detect_response_type(cleaned, intent, reasoning)
        markdown = self.format_markdown(cleaned)
        warnings = self.highlight_warnings(cleaned)
        suggestions = self.add_suggestions(cleaned, intent, reasoning)

        metadata = self.build_metadata(
            response=cleaned,
            llm_response=llm_response,
            response_type=response_type,
            formatting_start=start_time,
            cached=False
        )

        formatted = FormattedResponse(
            response=cleaned,
            success=True,
            markdown=markdown,
            response_type=response_type,
            warnings=warnings,
            suggestions=suggestions,
            metadata=metadata
        )

        # Cache
        if self.enable_cache:
            self._cache_response(cache_key, formatted)

        logger.info(
            f"Formatted response: type={response_type}, "
            f"length={len(cleaned)}, "
            f"time={metadata['formatting_time_ms']:.2f}ms"
        )

        return formatted

    def clean_response(self, text: str) -> str:
        """
        Clean raw LLM output:
        - Remove leading/trailing whitespace
        - Collapse multiple blank lines
        - Strip common prefixes/suffixes (e.g., 'Assistant:', 'AI:')
        """
        text = text.strip()
        # Remove duplicate blank lines
        text = re.sub(r'\n\s*\n', '\n\n', text)
        # Remove typical AI prefixes
        text = re.sub(r'^(AI|Assistant|Bot|Response):\s*', '', text, flags=re.IGNORECASE)
        # Remove trailing "---" or similar
        text = re.sub(r'\n---\s*$', '', text)
        return text.strip()

    def format_markdown(self, text: str) -> str:
        """
        Ensure proper Markdown formatting:
        - Fix headings (ensure space after #)
        - Fix bullet points (ensure space after - or *)
        - Detect and format simple tables if present
        """
        # Standardize headings
        text = re.sub(r'^(#{1,6})([^\s#])', r'\1 \2', text, flags=re.MULTILINE)
        # Fix bullet points
        text = re.sub(r'^(\s*)([-*])([^\s])', r'\1\2 \3', text, flags=re.MULTILINE)
        # Detect simple table patterns (e.g., rows with | and --- separators)
        # We'll leave them as-is but ensure they are surrounded by blank lines.
        # (A full table formatter would be complex; this is a basic cleanup.)
        return text

    def highlight_warnings(self, text: str) -> List[str]:
        """
        Extract safety-critical or warning statements from the response.

        Returns a list of warning strings found.
        """
        warnings = []
        lower_text = text.lower()
        for keyword in self.WARNING_KEYWORDS:
            if keyword.lower() in lower_text:
                # Find the sentence containing the keyword
                for sentence in re.split(r'(?<=[.!?])\s+', text):
                    if keyword.lower() in sentence.lower():
                        warnings.append(sentence.strip())
                        break  # avoid duplicate captures from same keyword
        return list(set(warnings))  # deduplicate

    def add_suggestions(
        self,
        text: str,
        intent: Optional[IntentObject],
        reasoning: Optional[ReasoningObject]
    ) -> List[str]:
        """
        Generate contextual suggestions based on intent and response content.
        - Extract actionable recommendations from the text.
        - If none found, generate generic follow-ups based on intent.
        """
        suggestions = []

        # Extract explicit recommendations from text
        for pattern in self.SUGGESTION_PATTERNS:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                sug = match.strip().rstrip('.')
                if sug and len(sug) > 5:
                    suggestions.append(sug.capitalize())

        # If no explicit suggestions, derive from intent/reasoning
        if not suggestions and reasoning:
            rtype = reasoning.reasoning_type
            if rtype == ReasoningType.DIAGNOSIS.value:
                suggestions.append("Schedule a thorough inspection with a certified technician.")
            elif rtype == ReasoningType.RECOMMENDATION.value:
                suggestions.append("Compare specifications before final decision.")
            elif rtype == ReasoningType.COMPARISON.value:
                suggestions.append("Review warranty terms for each option.")
            elif rtype == ReasoningType.KNOWLEDGE.value:
                suggestions.append("Check the manufacturer's documentation for more details.")

        # Add follow-up question suggestions if none
        if not suggestions:
            suggestions.append("Would you like a more detailed explanation?")

        return suggestions[:5]  # limit to 5 suggestions

    def detect_response_type(
        self,
        text: str,
        intent: Optional[IntentObject],
        reasoning: Optional[ReasoningObject]
    ) -> str:
        """
        Identify the type of response based on reasoning or content analysis.
        Falls back to intent type if no reasoning available.
        """
        if reasoning:
            return reasoning.reasoning_type
        if intent:
            return intent.intent_type or "general"
        return "general"

    def build_metadata(
        self,
        response: str,
        llm_response: LLMResponse,
        response_type: str,
        formatting_start: float,
        cached: bool = False
    ) -> Dict[str, Any]:
        """Construct metadata dictionary for the formatted response."""
        end_time = time.perf_counter()
        return {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "response_length": len(response),
            "formatting_time_ms": round((end_time - formatting_start) * 1000, 2),
            "model_name": llm_response.model,
            "cached": cached,
            "response_type": response_type,
            "llm_success": llm_response.success,
            "llm_tokens": llm_response.total_tokens
        }

    def _handle_error(self, llm_response: LLMResponse) -> FormattedResponse:
        """Create a formatted error response based on LLM failure."""
        error_msg = llm_response.error or "Unknown error"
        # Provide user-friendly message
        friendly = "I'm sorry, I couldn't generate a response at the moment. Please try again."

        return FormattedResponse(
            response=friendly,
            success=False,
            error=error_msg,
            markdown=friendly,
            response_type="error",
            metadata={
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "response_length": len(friendly),
                "formatting_time_ms": 0.0,
                "model_name": llm_response.model,
                "cached": False
            }
        )

    def _generate_cache_key(
        self,
        llm_response: LLMResponse,
        intent: Optional[IntentObject],
        reasoning: Optional[ReasoningObject]
    ) -> str:
        """Create a deterministic cache key."""
        # Use the raw response text as primary key (since same prompt should yield same formatting)
        # Add reasoning type to differentiate formatting nuances.
        rtype = reasoning.reasoning_type if reasoning else "none"
        raw = llm_response.response if llm_response.success else "error"
        # Hash to keep key size small
        import hashlib
        key = f"{raw[:200]}_{rtype}"
        return hashlib.md5(key.encode()).hexdigest()

    def _cache_response(self, key: str, formatted: FormattedResponse) -> None:
        """Store formatted response in cache with FIFO eviction."""
        with self._cache_lock:
            if len(self._cache) >= self.max_cache_size:
                self._cache.popitem(last=False)
            self._cache[key] = formatted

    def clear_cache(self) -> None:
        """Clear all cached formatted responses."""
        with self._cache_lock:
            self._cache.clear()
            logger.info("Response formatter cache cleared")

    def cache_size(self) -> int:
        """Return current cache size."""
        with self._cache_lock:
            return len(self._cache)

    @classmethod
    def reset_instance(cls) -> None:
        """Reset singleton instance (testing only)."""
        with cls._lock:
            cls._instance = None