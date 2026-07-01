"""Shared handler utilities."""

from functools import wraps
import time

from config import DB_MAX_RETRIES, DB_RETRY_DELAY, DB_CACHE_TTL
from cache_utils import TTLCache
from database import get_tyre_data, get_tyres

_db_cache = TTLCache(ttl_seconds=DB_CACHE_TTL)


def get_confidence_label(source: str, data_available: bool = True) -> str:
    labels = {
        ("database", True): "🟢 **Confidence: High** — Based on verified sensor data",
        ("database", False): "🔴 **Confidence: Low** — Tyre not found in database",
        ("business_rules", True): "🟢 **Confidence: High** — Based on business rules",
        ("knowledge_base", True): "🟡 **Confidence: Medium** — Based on knowledge base",
        ("ai_reasoning", True): "🟡 **Confidence: Medium** — AI-generated analysis",
        ("general_ai", True): "🟠 **Confidence: Low-Medium** — General AI response",
        ("glossary", True): "🟢 **Confidence: High** — Based on tyre glossary",
    }
    return labels.get(
        (source, data_available),
        "🟡 **Confidence: Medium**",
    )


def db_retry(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        last_error = None
        for attempt in range(DB_MAX_RETRIES):
            try:
                return func(*args, **kwargs)
            except Exception as exc:
                last_error = exc
                if attempt < DB_MAX_RETRIES - 1:
                    time.sleep(DB_RETRY_DELAY * (2 ** attempt))
        raise last_error
    return wrapper


@db_retry
def safe_get_tyre_data(tyre_id):
    cache_key = f"tyre_{tyre_id}"
    cached = _db_cache.get(cache_key)
    if cached is not None:
        return cached
    data = get_tyre_data(tyre_id)
    if not data.empty:
        _db_cache.set(cache_key, data)
    return data


@db_retry
def safe_get_tyres(**kwargs):
    cache_key = f"tyres_{hash(frozenset(kwargs.items()))}"
    cached = _db_cache.get(cache_key)
    if cached is not None:
        return cached
    data = get_tyres(**kwargs)
    _db_cache.set(cache_key, data)
    return data


def clear_db_cache() -> None:
    _db_cache.clear()
