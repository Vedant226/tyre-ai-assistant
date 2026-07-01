"""Application configuration and AI mode settings."""

OLLAMA_MODEL = "gemma3:4b"
MAX_CONTEXT_TURNS = 8
OLLAMA_TIMEOUT_SECONDS = 30
DB_MAX_RETRIES = 3
DB_RETRY_DELAY = 1.0
ANALYTICS_PAGE_SIZE = 10
ANALYTICS_HARD_CAP = 50
DB_CACHE_TTL = 120
KNOWLEDGE_CACHE_TTL = 600
AI_CACHE_TTL = 300

# Strict mode — fleet data, health, analytics (no hallucination)
STRICT_TEMPERATURE = 0.15

# General mode — world knowledge, F1, industry trivia
GENERAL_TEMPERATURE = 0.7

# Knowledge mode — tyre concepts with moderate creativity
KNOWLEDGE_TEMPERATURE = 0.35

INTENTS_STRICT_MODE = frozenset({
    "tyre_health",
    "analytics",
    "analytics_count",
    "compare",
    "predictive",
    "recommendation",
    "followup",
    "tyre_attribute",
    "merged_knowledge",
    "replacement_rank",
})

INTENTS_GENERAL_MODE = frozenset({
    "general",
    "greeting",
})
