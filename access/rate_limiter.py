"""Centralized Rate Limiter — runs before the AI pipeline.

Tracks per-user usage and enforces the subscription daily limit so expensive
processing (DB / RAG / LLM) never runs once quota is exhausted.

Storage is pluggable via access.storage backends:
  - Default: MemoryBackend (single process; used by tests).
  - Production: call ensure_persistent() to switch to a SQLite file so quota
    SURVIVES app restarts and is shared across processes.
Daily counters reset when the stored date != today; lifetime/token totals persist.
"""
import os
from dataclasses import dataclass, asdict, fields

from access import subscriptions
from access.storage import MemoryBackend, SqliteBackend

# ---- storage backend (swappable) ----
_backend = MemoryBackend()
_persistent_configured = False

_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "usage.db",
)


def set_backend(backend):
    """Replace the storage backend (tests use this to inject MemoryBackend).

    Closes the previous backend if it holds resources (e.g. a SQLite handle).
    """
    global _backend, _persistent_configured
    old = _backend
    _backend = backend
    _persistent_configured = isinstance(backend, SqliteBackend)
    if old is not None and old is not backend and hasattr(old, "close"):
        try:
            old.close()
        except Exception:
            pass


def ensure_persistent(path=None):
    """Switch to a file-backed SQLite store (idempotent). Call once at startup.

    Quota then survives restarts and is shared across processes.
    """
    global _backend, _persistent_configured
    if _persistent_configured:
        return _backend
    _backend = SqliteBackend(path or _DEFAULT_DB_PATH)
    _persistent_configured = True
    return _backend


@dataclass
class Usage:
    day: str = ""            # YYYY-MM-DD of the current daily window
    messages_today: int = 0
    lifetime_messages: int = 0
    tokens_used: int = 0
    last_request: str = ""   # ISO timestamp
    total_response_ms: float = 0.0
    response_count: int = 0

    @property
    def avg_response_ms(self):
        if self.response_count == 0:
            return 0.0
        return self.total_response_ms / self.response_count


_FIELD_NAMES = {f.name for f in fields(Usage)}


def _load(user_id):
    data = _backend.get(user_id)
    if not data:
        return Usage()
    # Defensive: ignore unknown keys so the schema can evolve safely.
    clean = {k: v for k, v in data.items() if k in _FIELD_NAMES}
    return Usage(**clean)


def _save(user_id, usage):
    _backend.put(user_id, asdict(usage))


def get_usage(user_id, today):
    """Load usage, rolling the daily counter over if the day changed."""
    usage = _load(user_id)
    if usage.day != today:
        usage.day = today
        usage.messages_today = 0
        _save(user_id, usage)   # persist the reset
    return usage


def messages_today(user_id, today):
    return get_usage(user_id, today).messages_today


def check_quota(user_id, plan, today):
    """Return (allowed: bool, used: int, limit: int).

    Does NOT consume quota — call record_request() after a successful run.
    """
    usage = get_usage(user_id, today)
    if subscriptions.is_unlimited(plan):
        return True, usage.messages_today, subscriptions.UNLIMITED
    limit = subscriptions.daily_limit(plan)
    return usage.messages_today < limit, usage.messages_today, limit


def record_request(user_id, today, now_iso, tokens=0):
    """Consume one message of quota and update counters."""
    usage = get_usage(user_id, today)
    usage.messages_today += 1
    usage.lifetime_messages += 1
    usage.tokens_used += tokens
    usage.last_request = now_iso
    _save(user_id, usage)
    return usage


def record_response_time(user_id, today, elapsed_ms):
    usage = get_usage(user_id, today)
    usage.total_response_ms += elapsed_ms
    usage.response_count += 1
    _save(user_id, usage)


def stats(user_id, today):
    usage = get_usage(user_id, today)
    d = asdict(usage)
    d["avg_response_ms"] = round(usage.avg_response_ms, 1)
    return d


def reset_user(user_id):
    _backend.delete(user_id)


def reset_all():
    _backend.clear()
