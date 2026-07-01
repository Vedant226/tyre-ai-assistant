"""Loads and caches the JSON config (roles, plans, permissions, users).

Everything in the access layer is configuration-driven — new roles, plans, or
permission mappings can be added by editing the JSON files, with no code change.
"""
import json
import os
from functools import lru_cache

_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
)


def _load(filename):
    path = os.path.join(_CONFIG_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def roles():
    return _load("roles.json")


@lru_cache(maxsize=1)
def plans():
    return _load("plans.json")


@lru_cache(maxsize=1)
def permissions():
    return _load("permissions.json")


@lru_cache(maxsize=1)
def users():
    return _load("users.json")


@lru_cache(maxsize=1)
def data_access():
    return _load("data_access.json")


@lru_cache(maxsize=1)
def db_query():
    """Config for the Universal Database Intelligence Engine
    (synonyms, tenant columns, sensitive-table capabilities)."""
    return _load("db_query.json")


def reload():
    """Clear caches so edited JSON is picked up without a restart."""
    roles.cache_clear()
    plans.cache_clear()
    permissions.cache_clear()
    users.cache_clear()
    data_access.cache_clear()
    db_query.cache_clear()
