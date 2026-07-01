"""Stable client identity for anonymous (guest) users.

A guest must keep the SAME identity — and therefore the same quota and
conversation — across a browser refresh, while two *different* browsers (even on
the same machine / IP) must stay isolated.

Mechanism: a random id is stored in the URL query string (``?gid=...``).
Pressing F5 reloads the exact same URL, so the id survives the refresh. A
freshly-opened browser hits the bare URL and mints its own id, so distinct
guests never share a quota bucket. This needs no cookie component and no reverse
proxy, so it works for a plain ``streamlit run`` as well as a hosted deployment.

Why not IP-based identity (the previous approach): every guest behind one
NAT/proxy — including two browser windows on the same PC — collapses into a
single quota bucket, which breaks the multi-user isolation requirement. The
query-string id is per-browser, which is exactly what guest isolation needs.
"""
import uuid

GUEST_QP_KEY = "gid"


def _query_params():
    """The Streamlit URL query-param store (raises if Streamlit is unavailable)."""
    import streamlit as st
    return st.query_params


def _new_id():
    return uuid.uuid4().hex[:12]


def stable_guest_id():
    """Return this browser's guest id, minting and persisting one if needed.

    Reads the ``gid`` URL query param (which survives a refresh). If it is
    absent, generates a new random id and writes it back into the query string
    so the next run — including the one triggered by a browser refresh — sees the
    same value.
    """
    qp = _query_params()
    existing = qp.get(GUEST_QP_KEY)
    if existing:
        return existing
    new_id = _new_id()
    try:
        qp[GUEST_QP_KEY] = new_id
    except Exception:
        # If the URL can't be written for any reason, still return a usable id;
        # it just won't survive this particular refresh.
        pass
    return new_id


def rotate_guest_id():
    """Mint a brand-new guest id (used on logout) and persist it to the URL."""
    new_id = _new_id()
    try:
        _query_params()[GUEST_QP_KEY] = new_id
    except Exception:
        pass
    return new_id


# ---- backward-compatible aliases (old IP-based API) ----
def guest_identity(fallback_token=""):
    """Deprecated alias kept for older callers — now returns the query-param id."""
    return stable_guest_id()


def identity_source(fallback_token=""):
    """Diagnostics: which signal backs the id."""
    return "query_param"
