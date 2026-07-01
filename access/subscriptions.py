"""Subscription plan helpers — limits and feature flags.

Subscriptions are INDEPENDENT of roles: a Fleet Manager can be on Free or
Enterprise. This module only answers "what does this plan allow / limit".
"""
from access import config_loader

UNLIMITED = -1


def plan_config(plan):
    return config_loader.plans().get(plan, {})


def plan_label(plan):
    return plan_config(plan).get("label", plan)


def daily_limit(plan):
    """Messages allowed per day. -1 means unlimited."""
    return plan_config(plan).get("daily_messages", 0)


def is_unlimited(plan):
    return daily_limit(plan) == UNLIMITED


def allows_exports(plan):
    return bool(plan_config(plan).get("exports", False))


def allows_advanced_analytics(plan):
    return bool(plan_config(plan).get("advanced_analytics", False))


def quota_label(plan, used_today):
    """Human-readable quota string for the UI."""
    if is_unlimited(plan):
        return "Unlimited"
    limit = daily_limit(plan)
    remaining = max(0, limit - used_today)
    return f"{remaining} / {limit} messages remaining today"
