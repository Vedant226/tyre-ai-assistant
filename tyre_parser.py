"""Context-aware tyre ID and numeric parameter extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# Intents where a bare number after "tyre" is a tyre ID
TYRE_ID_INTENTS = frozenset({
    "tyre_health",
    "tyre_attribute",
    "compare",
    "merged_knowledge",
})

# Intents where numbers are fleet/analytics parameters, NOT tyre IDs
NON_TYRE_ID_INTENTS = frozenset({
    "analytics",
    "analytics_count",
    "predictive",
    "replacement_rank",
    "glossary",
    "knowledge",
    "general",
    "greeting",
    "followup",
    "recommendation",
})


@dataclass
class ParsedNumbers:
    """Numeric parameters extracted from a query."""

    limit: Optional[int] = None
    nsd_exact: Optional[float] = None
    nsd_min: Optional[float] = None
    nsd_max: Optional[float] = None
    raw_numbers: list[str] = field(default_factory=list)


@dataclass
class TyreParseResult:
    tyre_ids: list[str] = field(default_factory=list)
    numbers: ParsedNumbers = field(default_factory=ParsedNumbers)


# Explicit tyre-ID patterns (high confidence)
_TYRE_ID_PATTERNS = [
    re.compile(
        r"(?:tyre|tire)\s*(?:id)?\s*#?\s*(\d+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:show|check|status|report|fetch|inspect|analyze|analyse|get)"
        r"\s+(?:tyre|tire)\s*(?:id)?\s*#?\s*(\d+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"status\s+of\s+(?:tyre|tire)\s*(?:id)?\s*#?\s*(\d+)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:tyre|tire)\s*#?\s*(\d+)\s+(?:company|brand|make|manufacturer|"
        r"supplier|vendor|model|position|vehicle|health|status|report|"
        r"shoulder|center|pressure|defect|issue|unhealthy|wear)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:is|are)\s+(?:tyre|tire)?\s*#?\s*(\d+)\s+"
        r"(?:safe|dangerous|risky|okay|ok|good|bad|critical|worn|unhealthy)",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:tell\s+me\s+about|info\s+on|details?\s+(?:of|for|on|about))"
        r"\s+(?:tyre|tire)\s*(?:id)?\s*#?\s*(\d+)",
        re.IGNORECASE,
    ),
]

_COMPARE_PATTERN = re.compile(
    r"compare\s+(?:tyre|tire)?\s*#?\s*(\d+)\s+"
    r"(?:and|vs|with|to|&)\s+"
    r"(?:tyre|tire)?\s*#?\s*(\d+)",
    re.IGNORECASE,
)

_TOP_LIMIT = re.compile(r"top\s+(\d+)", re.IGNORECASE)
_BELOW_NSD = re.compile(
    r"(?:below|under|less\s+than)\s+(\d+(?:\.\d+)?)\s*(?:mm\s*)?(?:nsd|tread|depth)?",
    re.IGNORECASE,
)
_ABOVE_NSD = re.compile(
    r"(?:above|over|more\s+than)\s+(\d+(?:\.\d+)?)\s*(?:mm\s*)?(?:nsd|tread|depth)?",
    re.IGNORECASE,
)
_NSD_OF = re.compile(
    r"(?:nsd|tread|depth)\s+(?:of\s+)?(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_ZERO_NSD = re.compile(
    r"(?:\b0\s*(?:mm\s*)?nsd\b|\bnsd\b.*\b0\b|\b0\b.*\bnsd\b|"
    r"nsd\s+(?:of\s+)?0\b|have\s+0\s+nsd|with\s+0\s+nsd)",
    re.IGNORECASE,
)


def extract_tyre_ids(text: str, intent: str, session_tyre_id: Optional[str] = None) -> list[str]:
    """Extract tyre IDs only when intent warrants it."""
    if intent == "compare":
        match = _COMPARE_PATTERN.search(text)
        if match:
            return [match.group(1), match.group(2)]
        return []

    if intent == "followup" and session_tyre_id:
        return [session_tyre_id]

    if intent not in TYRE_ID_INTENTS:
        return []

    for pattern in _TYRE_ID_PATTERNS:
        match = pattern.search(text)
        if match:
            return [match.group(1)]

    # Contextual reference without explicit ID
    if intent == "tyre_health" and session_tyre_id:
        contextual = re.search(
            r"(?:check|inspect|analyze|replace|fix|show)\s+(?:it|this|that)|"
            r"is\s+(?:it|this|that)\s+(?:safe|okay|ok|good|bad|worn|risky)|"
            r"(?:its?|this|that)\s+(?:status|condition|health|report|nsd)",
            text,
            re.IGNORECASE,
        )
        if contextual:
            return [session_tyre_id]

    return []


def extract_numbers(text: str, intent: str) -> ParsedNumbers:
    """Extract fleet/analytics numeric parameters — never confuse limit with tyre ID."""
    lower = text.lower()
    result = ParsedNumbers(raw_numbers=re.findall(r"\d+(?:\.\d+)?", lower))

    if intent in ("analytics", "replacement_rank", "predictive"):
        top = _TOP_LIMIT.search(lower)
        if top:
            result.limit = int(top.group(1))
        elif result.raw_numbers and intent == "analytics":
            # "top 10 risky" — first number is limit when preceded by top
            if "top" in lower and result.raw_numbers:
                result.limit = int(float(result.raw_numbers[0]))

    if intent in ("analytics", "analytics_count"):
        if _ZERO_NSD.search(lower):
            result.nsd_exact = 0.0
        else:
            below = _BELOW_NSD.search(lower)
            if below:
                result.nsd_max = float(below.group(1))
            above = _ABOVE_NSD.search(lower)
            if above:
                result.nsd_min = float(above.group(1))
            nsd_of = _NSD_OF.search(lower)
            if nsd_of and result.nsd_exact is None:
                val = float(nsd_of.group(1))
                if "how many" in lower or "count" in lower or "total" in lower:
                    result.nsd_exact = val

        # "below 5 nsd" — number before nsd keyword
        if result.nsd_max is None and "below" in lower and result.raw_numbers:
            if "nsd" in lower or "tread" in lower or "depth" in lower:
                result.nsd_max = float(result.raw_numbers[-1])

        if result.nsd_min is None and any(w in lower for w in ("above", "over")):
            if result.raw_numbers and ("nsd" in lower or "tread" in lower):
                result.nsd_min = float(result.raw_numbers[-1])

    if intent == "analytics_count" and result.raw_numbers:
        if result.nsd_exact is None and result.nsd_max is None and result.nsd_min is None:
            if any(w in lower for w in ("below", "under", "less than")):
                result.nsd_max = float(result.raw_numbers[-1])
            elif any(w in lower for w in ("above", "over", "more than")):
                result.nsd_min = float(result.raw_numbers[-1])

    return result


def parse_query(text: str, intent: str, session_tyre_id: Optional[str] = None) -> TyreParseResult:
    return TyreParseResult(
        tyre_ids=extract_tyre_ids(text, intent, session_tyre_id),
        numbers=extract_numbers(text, intent),
    )
