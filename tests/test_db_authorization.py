"""Hermetic unit tests for the authorization-first DB layer (no database).

Covers: DataScope SQL generation + fail-closed, UserContext.data_scope() per
role, db_authorization.authorize() per role, and the planner's non-DB routing.
Run:  venv/Scripts/python.exe -m pytest tests/test_db_authorization.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import auth, db_authorization, db_planner
from access.data_scope import DataScope


# --------------------------------------------------------------------------
# DataScope — SQL fragments + fail-closed
# --------------------------------------------------------------------------
def test_unrestricted_has_no_filter():
    sql, params = DataScope.unrestricted().where("t")
    assert sql == "" and params == {}


def test_blocked_emits_zero_row_guard():
    sql, params = DataScope.blocked().where("t")
    assert sql.strip() == "AND 1=0" and params == {}


def test_entity_scope_uses_subquery_and_param():
    sql, params = DataScope.for_entity(1).where("t")
    assert "t.vehicle_id IN (SELECT id FROM vehicles WHERE tp_entity_id = :scope_entity)" in sql
    assert params == {"scope_entity": 1}


def test_entity_scope_without_id_fails_closed():
    sql, _ = DataScope.for_entity(None).where("t")
    assert sql.strip() == "AND 1=0"


def test_assigned_vehicles_filter():
    sql, params = DataScope.for_assigned(vehicle_ids=[59], tyre_ids=[]).where("t")
    assert "t.vehicle_id IN (:scope_v0)" in sql
    assert params == {"scope_v0": 59}


def test_assigned_tyres_filter():
    sql, params = DataScope.for_assigned(vehicle_ids=[], tyre_ids=[203, 205]).where("t")
    assert "t.tyre_id IN (:scope_t0,:scope_t1)" in sql
    assert params == {"scope_t0": 203, "scope_t1": 205}


def test_assigned_combines_with_or():
    sql, _ = DataScope.for_assigned(vehicle_ids=[59], tyre_ids=[203]).where("t")
    assert " OR " in sql and "vehicle_id" in sql and "tyre_id" in sql


def test_assigned_with_nothing_fails_closed():
    sql, _ = DataScope.for_assigned([], []).where("t")
    assert sql.strip() == "AND 1=0"


def test_empty_alias_drops_prefix():
    sql, _ = DataScope.for_assigned(vehicle_ids=[1]).where("")
    assert "vehicle_id IN (:scope_v0)" in sql and "t.vehicle_id" not in sql


def test_cache_key_distinguishes_users():
    a = DataScope.for_assigned(vehicle_ids=[59]).cache_key()
    b = DataScope.for_assigned(vehicle_ids=[68]).cache_key()
    assert a != b
    assert DataScope.unrestricted().cache_key() != DataScope.blocked().cache_key()


# --------------------------------------------------------------------------
# UserContext.data_scope() per role (real config/users.json)
# --------------------------------------------------------------------------
def _user(username):
    u = auth.authenticate(username, "demo")
    assert u is not None, f"demo user {username} should authenticate"
    return u


def test_admin_scope_unrestricted():
    assert _user("admin.demo").data_scope().is_unrestricted


def test_fleet_manager_scope_is_entity():
    s = _user("fleet.demo").data_scope()
    assert s.kind == "entity" and s.entity_id == 1


def test_transport_manager_scope_assigned_vehicles():
    s = _user("transport.demo").data_scope()
    assert s.kind == "assigned" and s.vehicle_ids == (59,) and s.tyre_ids == ()


def test_engineer_scope_assigned_tyres():
    s = _user("engineer.demo").data_scope()
    assert s.kind == "assigned" and s.tyre_ids == (203, 205, 210)


def test_member_scope_assigned_tyres():
    s = _user("member.demo").data_scope()
    assert s.kind == "assigned" and s.tyre_ids == (204, 211)


def test_guest_scope_blocked():
    assert auth.guest_context("x").data_scope().is_blocked


# --------------------------------------------------------------------------
# db_authorization.authorize() — capability re-check + scope (no DB)
# --------------------------------------------------------------------------
def test_guest_denied_tyre_lookup():
    d = db_authorization.authorize(auth.guest_context("g"), "tyre_lookup")
    assert not d.allowed and d.reason in ("role", "subscription")
    assert "🔒" in d.message


def test_fleet_manager_authorized_with_entity_scope():
    d = db_authorization.authorize(_user("fleet.demo"), "tyre_lookup")
    assert d.allowed and d.scope.kind == "entity"


def test_member_denied_predictions_by_role():
    # member role has no 'predictions' capability.
    d = db_authorization.authorize(_user("member.demo"), "predictions")
    assert not d.allowed and d.reason == "role"


def test_store_manager_denied_tyre_lookup_by_role():
    d = db_authorization.authorize(_user("store.demo"), "tyre_lookup")
    assert not d.allowed and d.reason == "role"


def test_admin_authorized_unrestricted():
    d = db_authorization.authorize(_user("admin.demo"), "predictions")
    assert d.allowed and d.scope.is_unrestricted


# --------------------------------------------------------------------------
# Planner — non-DB intents never touch the database
# --------------------------------------------------------------------------
def test_planner_knowledge_requires_no_db():
    p = db_planner.plan(auth.guest_context("g"), "knowledge", {})
    assert not p.requires_db and p.allowed


def test_planner_greeting_requires_no_db():
    p = db_planner.plan(auth.guest_context("g"), "greeting", {})
    assert not p.requires_db and p.allowed


def _run():
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"  PASS  {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"\n{passed} passed, {failed} failed (of {passed + failed})")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run() else 0)
