"""Centralized Permission Engine.

The ONLY place permission logic lives — no scattered checks elsewhere.

Effective access = role capabilities  ∩  plan features
  - Role decides WHICH business modules a user may use.
  - Plan decides WHICH of those are unlocked by their subscription.
Both support the "*" wildcard (administrator role / enterprise plan).
"""
from access import config_loader


def _has(capability, granted_list):
    return "*" in granted_list or capability in granted_list


def role_capabilities(role):
    cfg = config_loader.roles().get(role)
    if not cfg:
        return []
    return cfg.get("capabilities", [])


def plan_features(plan):
    cfg = config_loader.plans().get(plan)
    if not cfg:
        return []
    return cfg.get("features", [])


def role_has_capability(role, capability):
    return _has(capability, role_capabilities(role))


def plan_unlocks(plan, capability):
    return _has(capability, plan_features(plan))


def capability_for_intent(intent):
    """Which capability an AI-pipeline intent requires (default: knowledge)."""
    mapping = config_loader.permissions().get("intent_capability", {})
    return mapping.get(intent, "knowledge")


def is_public(capability):
    return capability in config_loader.permissions().get(
        "public_capabilities", []
    )


def check_capability(role, plan, capability):
    """Return (allowed: bool, reason: str).

    reason is one of: "ok", "role", "subscription".
    Public capabilities (e.g. knowledge) are always allowed.
    """
    if is_public(capability):
        return True, "ok"
    if not role_has_capability(role, capability):
        return False, "role"
    if not plan_unlocks(plan, capability):
        return False, "subscription"
    return True, "ok"


def effective_capabilities(role, plan):
    """The capabilities actually usable = role ∩ plan (wildcards expanded)."""
    rcaps = role_capabilities(role)
    if "*" in rcaps:
        # Admin: limited only by the plan.
        feats = plan_features(plan)
        if "*" in feats:
            # Everything the system knows about.
            all_caps = set()
            for r in config_loader.roles().values():
                all_caps.update(c for c in r.get("capabilities", []) if c != "*")
            return sorted(all_caps)
        return sorted(set(feats))
    out = []
    for c in rcaps:
        if plan_unlocks(plan, c) or is_public(c):
            out.append(c)
    return out
