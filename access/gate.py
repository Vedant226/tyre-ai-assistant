"""The pre-pipeline gate.

Runs in this order BEFORE any expensive work (DB / RAG / LLM):
    1. Permission check   (role  ∩  plan  for the intent's capability)
    2. Rate-limit check   (subscription daily quota)

If either fails, the AI pipeline is never invoked and a friendly message is
returned. Quota is only consumed for an allowed, rate-limited intent.
"""
from dataclasses import dataclass

from access import config_loader, permissions, rate_limiter, subscriptions


@dataclass
class GateDecision:
    allowed: bool
    reason: str          # "ok" | "role" | "subscription" | "quota"
    message: str = ""
    capability: str = ""
    consume_quota: bool = False


def _upgrade_hint(plan):
    nxt = {
        "free_guest": "Member or Professional",
        "member": "Professional",
        "professional": "Enterprise",
    }.get(plan)
    return f" Upgrade to **{nxt}** for more access." if nxt else ""


def check_access(user, intent):
    """user: UserContext, intent: str -> GateDecision.

    Does not mutate quota; call rate_limiter.record_request() after a
    successful pipeline run when decision.consume_quota is True.
    """
    perms_cfg = config_loader.permissions()
    capability = permissions.capability_for_intent(intent)

    # --- 1. Permission (role ∩ plan) ---
    allowed, why = permissions.check_capability(user.role, user.plan, capability)
    if not allowed:
        if why == "role":
            msg = (
                f"🔒 Your role (**{user.role_label}**) doesn't include "
                f"**{capability.replace('_', ' ')}** access. "
                "Contact your administrator if you need it."
            )
        else:  # subscription
            msg = (
                f"🔒 **{capability.replace('_', ' ').title()}** isn't included "
                f"in your **{user.plan_label}** plan."
                + _upgrade_hint(user.plan)
            )
        return GateDecision(False, why, msg, capability, False)

    # --- 2. Rate limit (only for rate-limited intents) ---
    rate_limited = intent in perms_cfg.get("rate_limited_intents", [])
    if rate_limited:
        ok, used, limit = rate_limiter.check_quota(
            user.user_id, user.plan, _today()
        )
        if not ok:
            msg = (
                f"⏳ You've reached your daily AI limit "
                f"({used}/{limit} messages on the **{user.plan_label}** plan). "
                "Please wait until your quota resets tomorrow"
                + (_upgrade_hint(user.plan) or ".")
            )
            return GateDecision(False, "quota", msg, capability, False)

    return GateDecision(True, "ok", "", capability, rate_limited)


# Injected so the module stays testable without a clock dependency.
_today_fn = None


def set_today_provider(fn):
    global _today_fn
    _today_fn = fn


def _today():
    if _today_fn is not None:
        return _today_fn()
    from datetime import date
    return date.today().isoformat()
