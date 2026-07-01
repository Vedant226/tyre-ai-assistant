"""Authentication — establishes a UserContext.

Demo-grade: validates against config/users.json (plaintext passwords for the
demo). The output (a UserContext) is identical in shape to what a real SSO / DB
auth backend would produce, so the rest of the system is backend-agnostic.
"""
from access import config_loader
from access.session_memory import SessionMemory
from access.user_context import UserContext


def _new_session(user_id, language):
    sid = f"sess-{user_id}"
    return SessionMemory(session_id=sid, user_id=user_id, language=language)


def guest_context(session_suffix=""):
    """Anonymous, temporary session — knowledge-only, free guest plan."""
    user_id = "guest" + (f"-{session_suffix}" if session_suffix else "")
    session = _new_session(user_id, "english")
    return UserContext(
        user_id=user_id,
        name="Guest",
        role="guest",
        plan="free_guest",
        session_id=session.session_id,
        organization="",
        company="",
        language="english",
        is_guest=True,
        session=session,
    )


def authenticate(username, password):
    """Return a UserContext on success, or None on bad credentials."""
    record = config_loader.users().get("users", {}).get(username)
    if not record or record.get("password") != password:
        return None

    session = _new_session(username, record.get("language", "english"))
    return UserContext(
        user_id=username,
        name=record.get("name", username),
        role=record.get("role", "member"),
        plan=record.get("plan", "member"),
        session_id=session.session_id,
        organization=record.get("organization", ""),
        company=record.get("company", ""),
        entity_id=record.get("entity_id"),
        assigned_fleet=record.get("assigned_fleet", ""),
        assigned_vehicles=record.get("assigned_vehicles", []),
        assigned_tyres=record.get("assigned_tyres", []),
        language=record.get("language", "english"),
        is_guest=False,
        session=session,
    )


def list_demo_users():
    """(username, label) pairs for the login UI."""
    out = []
    for uname, rec in config_loader.users().get("users", {}).items():
        roles = config_loader.roles()
        rlabel = roles.get(rec.get("role"), {}).get("label", rec.get("role"))
        out.append((uname, f"{rec.get('name')} — {rlabel}"))
    return out
