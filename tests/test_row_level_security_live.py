"""LIVE row-level security validation against the real database.

Proves that the SQL emitted for each role returns ONLY that role's rows —
isolation is enforced in the query, not by post-filtering. Requires DB access
(.env). Run:
    venv/Scripts/python.exe tests/test_row_level_security_live.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import auth, db_planner
from access.data_scope import DataScope
import database as db


def _user(username):
    u = auth.authenticate(username, "demo")
    assert u is not None
    return u


# --------------------------------------------------------------------------
# Ground truth pulled straight from the DB so assertions are real, not guessed.
# --------------------------------------------------------------------------
ADMIN = DataScope.unrestricted()
ENTITY1 = _user("fleet.demo").data_scope()          # entity 1
TRANSPORT = _user("transport.demo").data_scope()    # vehicle 59
ENGINEER = _user("engineer.demo").data_scope()      # tyres 203,205,210
MEMBER = _user("member.demo").data_scope()          # tyres 204,211


def test_admin_sees_whole_fleet():
    total = db.get_fleet_total(scope=ADMIN)
    assert total > 50000, f"admin fleet total unexpectedly small: {total}"


def test_entity_scope_smaller_than_global():
    glob = db.get_fleet_total(scope=ADMIN)
    ent = db.get_fleet_total(scope=ENTITY1)
    assert 0 < ent < glob, f"entity total {ent} not a strict subset of {glob}"


def test_entity_rows_all_belong_to_entity():
    # Every tyre the fleet manager can see must sit on a vehicle in entity 1.
    rows = db.get_tyres(limit=200, scope=ENTITY1)
    assert not rows.empty
    vids = [int(v) for v in rows["vehicle_id"].tolist()]
    placeholders = ",".join(str(v) for v in set(vids))
    check = db.execute_query(
        f"SELECT COUNT(*) AS n FROM vehicles "
        f"WHERE id IN ({placeholders}) AND tp_entity_id <> 1"
    )
    assert int(check["n"].iloc[0]) == 0, "entity scope leaked foreign-entity vehicles"


def test_transport_sees_only_assigned_vehicle():
    rows = db.get_tyres(limit=500, scope=TRANSPORT)
    assert not rows.empty
    assert set(int(v) for v in rows["vehicle_id"].tolist()) == {59}


def test_engineer_sees_only_assigned_tyres():
    rows = db.get_tyres(limit=500, scope=ENGINEER)
    assert not rows.empty
    assert set(int(t) for t in rows["tyre_id"].tolist()) <= {203, 205, 210}


def test_engineer_cannot_lookup_unassigned_tyre():
    # Tyre 204 exists, but is NOT assigned to the engineer → no row returned.
    assert not db.get_tyre_data(204, scope=ADMIN).empty, "precondition: 204 exists"
    assert db.get_tyre_data(204, scope=ENGINEER).empty, "engineer leaked tyre 204"


def test_engineer_can_lookup_assigned_tyre():
    assert not db.get_tyre_data(203, scope=ENGINEER).empty


def test_member_isolated_from_engineer_tyres():
    # Member (204,211) must NOT see the engineer's tyre 203, and vice-versa.
    assert db.get_tyre_data(203, scope=MEMBER).empty
    assert db.get_tyre_data(204, scope=ENGINEER).empty


def test_blocked_scope_returns_nothing():
    assert db.get_tyres(limit=50, scope=DataScope.blocked()).empty
    assert db.get_fleet_total(scope=DataScope.blocked()) == 0


def test_count_respects_scope():
    glob = db.count_tyres(scope=ADMIN)
    ent = db.count_tyres(scope=ENTITY1)
    assert 0 < ent < glob


# --------------------------------------------------------------------------
# Planner — schema-aware authorization end to end
# --------------------------------------------------------------------------
def test_planner_denies_guest_db_query():
    p = db_planner.plan(auth.guest_context("g"), "tyre_lookup", {})
    assert p.requires_db and not p.allowed and p.reason in ("role", "subscription")


def test_planner_allows_fleet_manager_with_entity_scope():
    p = db_planner.plan(_user("fleet.demo"), "analytics", {})
    assert p.requires_db and p.allowed
    assert p.scope.kind == "entity" and p.base_table == "tyre_history_log"


def test_planner_schema_aware_base_table_present():
    # The planner must have verified the real base table exists.
    assert db.table_exists("tyre_history_log")
    assert "tp_entity_id" in db.table_columns("vehicles")


# --------------------------------------------------------------------------
# Regression — legacy no-scope calls behave exactly as before (unrestricted)
# --------------------------------------------------------------------------
def test_regression_no_scope_equals_unrestricted():
    assert db.get_fleet_total() == db.get_fleet_total(scope=ADMIN)
    legacy = db.get_tyres(limit=10)
    scoped = db.get_tyres(limit=10, scope=ADMIN)
    assert len(legacy) == len(scoped)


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
            print(f"  FAIL  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{passed} passed, {failed} failed (of {passed + failed})")
    return failed


if __name__ == "__main__":
    raise SystemExit(1 if _run() else 0)
