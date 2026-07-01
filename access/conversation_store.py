"""Cross-refresh persistence for an anonymous guest's conversation.

The rate limiter already persists *quota* (keyed by user id). This persists the
matching *conversation* — the visible chat transcript plus the structured
``SessionMemory`` — so a browser refresh keeps the guest's history and context,
not just their remaining quota.

Keyed by the stable guest id (see ``access.identity``). Backed by the same
SQLite file as usage, but in a separate ``conversations`` table, so it survives
app restarts and is shared across processes. Values are JSON.
"""
import json
import os

from access.storage import SqliteBackend

_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "usage.db",
)

_backend = None


def _store():
    global _backend
    if _backend is None:
        _backend = SqliteBackend(_DEFAULT_DB_PATH, table="conversations")
    return _backend


def set_backend(backend):
    """Inject a backend (tests use MemoryBackend)."""
    global _backend
    _backend = backend


def _json_safe(obj):
    """Drop anything non-serializable (e.g. DataFrames) via a json round-trip."""
    return json.loads(json.dumps(obj, default=str))


def save(guest_id, messages, session_memory=None):
    """Persist a guest's transcript (+ optional session memory) by id."""
    if not guest_id:
        return
    record = {"messages": list(messages or [])}
    if session_memory is not None:
        record["memory"] = session_memory.to_dict()
    _store().put(guest_id, _json_safe(record))


def load(guest_id):
    """Return the saved record ``{"messages": [...], "memory": {...}}`` or None."""
    if not guest_id:
        return None
    return _store().get(guest_id)


def clear(guest_id):
    """Forget a guest's saved conversation (used on Clear Chat / logout)."""
    if guest_id:
        _store().delete(guest_id)
