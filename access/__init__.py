"""
Enterprise access layer for the Tyre AI Assistant.

Sits BEFORE the AI pipeline and provides:
  authentication -> subscription -> rate limiting -> permissions ->
  session memory -> UserContext

The existing AI pipeline (ai/*, handlers, database) is NOT modified — it only
receives an additional UserContext (carried in Streamlit session state).
"""
from access.user_context import UserContext
from access.gate import GateDecision, check_access
from access.session_memory import SessionMemory
from access import auth, permissions, subscriptions, rate_limiter

__all__ = [
    "UserContext",
    "GateDecision",
    "check_access",
    "SessionMemory",
    "auth",
    "permissions",
    "subscriptions",
    "rate_limiter",
]
