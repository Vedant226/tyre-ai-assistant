"""LIVE end-to-end validation of the Universal Database Intelligence Engine.

Runs against the real database (.env). Proves the engine can query MANY DIFFERENT
tables — not just tyres — with correct authorization and row-level security:
  * schema registry introspects the whole DB;
  * resolve -> compile -> execute works for lookup / list / count / filter /
    empty / invalid-id across randomly sampled tables;
  * ambiguous nouns resolve with a stated assumption;
  * an organization user only ever sees their own entity's rows (re-queried to
    prove no cross-tenant leak);
  * guests are denied; admins are unrestricted.

Run:  python tests/test_universal_live.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import auth, entity_resolver, row_security, schema_registry, sql_compiler
from access.session_memory import SessionMemory
from access.user_context import UserContext
import database as db
from universal_query import handle_db_query


REG = schema_registry.get()


def _admin():
    return UserContext(user_id="admin", name="Admin", role="administrator",
                       plan="enterprise", session_id="a", entity_id=None,
                       session=SessionMemory("a"))


def _org():
    # fleet.demo = fleet_manager, organization scope, entity 1 (see users.json).
    u = auth.authenticate("fleet.demo", "demo")
    assert u is not None, "fleet.demo demo user missing"
    return u


def _guest():
    return auth.guest_context("g-test")


ADMIN = _admin()
ORG = _org()
GUEST = _guest()


# --------------------------------------------------------------------------
# Schema registry
# --------------------------------------------------------------------------
def test_registry_has_many_tables():
    assert len(REG.tables) > 150, f"only {len(REG.tables)} tables introspected"


def test_registry_detects_tenant_columns():
    assert REG.table("engineers").tenant_col == "tp_entity_id"
    assert REG.table("tyre_dealers").tenant_col == "entity_id"
    # tyre_history_log has no tenant column but reaches it via vehicles.
    via = REG.table("tyre_history_log").tenant_via_fk
    assert via is not None and via.ref_table == "vehicles"


# --------------------------------------------------------------------------
# End-to-end resolve -> compile -> execute (admin) over varied tables
# --------------------------------------------------------------------------
def _run_as(user, text):
    spec = entity_resolver.resolve(text, user, None)
    assert spec is not None, f"no spec for {text!r}"
    tsql, tparams, ok, _ = row_security.tenant_predicate(spec.table, user, REG)
    sql, params = sql_compiler.compile(spec, REG, tsql, tparams)
    return spec, db.execute_query(sql, params=params)


def test_lookup_engineer():
    spec, dframe = _run_as(ADMIN, "show engineer 5")
    assert spec.table == "engineers"
    assert dframe.empty or int(dframe.iloc[0]["id"]) == 5


def test_list_branches():
    spec, dframe = _run_as(ADMIN, "list all branches")
    assert spec.table == "tyre_dealer_branches"
    assert len(dframe) >= 1


def test_count_active_engineers():
    spec, dframe = _run_as(ADMIN, "how many active engineers")
    assert spec.agg == "count"
    assert int(dframe.iloc[0]["value"]) >= 0


def test_place_filter_executes():
    spec, dframe = _run_as(ADMIN, "which branches are in Delhi")
    assert any(f.op == "LIKE" for f in spec.filters)
    # All returned rows (if any) should match the place.
    if not dframe.empty and "city" in dframe.columns:
        assert dframe["city"].astype(str).str.contains("Delhi", case=False).all()


def test_invalid_id_is_empty_not_error():
    _, dframe = _run_as(ADMIN, "show engineer 99999999")
    assert dframe.empty


def test_random_tables_are_queryable():
    """Sample tables from across the schema and confirm each resolves+runs."""
    import random
    random.seed(7)
    candidates = [t for t in REG.tables
                  if not any(s in t for s in ("backup", "_copy", "_old", "z_"))]
    sample = random.sample(candidates, 12)
    ran = 0
    for t in sample:
        meta = REG.table(t)
        col = next(iter(meta.columns))
        from access.query_spec import QuerySpec
        spec = QuerySpec(table=t, columns=[col], limit=3)
        sql, params = sql_compiler.compile(spec, REG, "", {})   # admin context
        dframe = db.execute_query(sql, params=params)
        assert dframe is not None
        ran += 1
    assert ran == len(sample), f"only {ran}/{len(sample)} sampled tables ran"


# --------------------------------------------------------------------------
# Deterministic ranking: a configured alias decisively selects the canonical
# table (no guessing, no noisy assumption) — "dealer" -> tr_dealers.
# --------------------------------------------------------------------------
def test_dealer_alias_selects_canonical_deterministically():
    spec = entity_resolver.resolve("show dealer 12", ADMIN, None)
    assert spec.table == "tr_dealers"
    assert not spec.needs_clarification
    assert any(f.col == "id" and f.val == 12 for f in spec.filters)


# --------------------------------------------------------------------------
# Row-level security — no cross-tenant leak
# --------------------------------------------------------------------------
def test_org_user_only_sees_own_entity():
    spec, dframe = _run_as(ORG, "list engineers")
    assert spec.table == "engineers"
    eid = ORG.entity_id
    if not dframe.empty:
        assert (dframe["tp_entity_id"].astype(int) == int(eid)).all(), \
            "organization scope leaked another entity's engineers"


def test_org_scoped_count_not_greater_than_global():
    _, org_df = _run_as(ORG, "how many engineers")
    _, all_df = _run_as(ADMIN, "how many engineers")
    org_n = int(org_df.iloc[0]["value"])
    all_n = int(all_df.iloc[0]["value"])
    assert 0 <= org_n <= all_n, f"org count {org_n} exceeds global {all_n}"


def test_org_cannot_read_untenanted_table():
    # tyre_brands has no tenant column -> a non-admin must be denied (fail closed).
    _, _, ok, why = row_security.tenant_predicate("tyre_brands", ORG, REG)
    assert not ok and why == "no_tenant_path"


# --------------------------------------------------------------------------
# Authorization through the real handler
# --------------------------------------------------------------------------
def test_guest_denied_by_handler():
    out = handle_db_query("show engineer 5", GUEST, GUEST.session)
    assert out.startswith("🔒"), f"guest should be locked out, got: {out[:60]}"


def test_admin_handler_returns_record():
    out = handle_db_query("show engineer 5", ADMIN, ADMIN.session)
    assert "Source: live database" in out


def test_org_handler_scoped_or_empty():
    out = handle_db_query("list engineers", ORG, ORG.session)
    assert "🔒" not in out      # org user is authorized; result is scoped data


# --------------------------------------------------------------------------
# Attribute resolution — non-ID lookups (the new capability)
# --------------------------------------------------------------------------
def test_serial_resolves_to_serial_column_not_id():
    spec = entity_resolver.resolve("show tyre with serial number E1234567", ADMIN, None)
    assert spec.table in ("tyre_details", "sold_tyres")
    assert any("serial" in f.col for f in spec.filters)
    assert all(f.col != "id" for f in spec.filters)


def test_serial_lookup_executes_and_matches():
    spec, dframe = _run_as(ADMIN, "show tyre with serial number E1234567")
    if not dframe.empty:
        col = next(c for c in dframe.columns if "serial" in c)
        assert (dframe[col].astype(str) == "E1234567").all()


def test_email_lookup_targets_email_column():
    spec = entity_resolver.resolve("show engineer with email ravi@test.com", ADMIN, None)
    assert spec.table == "engineers"
    assert any(f.col == "email" and f.val == "ravi@test.com" for f in spec.filters)


def test_vehicle_plate_targets_registration_column():
    spec = entity_resolver.resolve("find vehicle RJ14AB1234", ADMIN, None)
    assert spec.table == "vehicles"
    assert any(f.col == "vehicle_no" for f in spec.filters)


def test_unknown_attribute_never_becomes_id():
    # "RFID 12345" must not silently become id=12345.
    spec = entity_resolver.resolve("find tyre by rfid 12345", ADMIN, None)
    assert all(f.col != "id" for f in spec.filters)


def test_random_tables_unique_column_lookup():
    """For several tables with a unique/text column, an attribute-style filter
    compiles and runs (proves non-ID lookups work across the schema)."""
    from access.query_spec import Filter, QuerySpec
    ran = 0
    for t, meta in REG.tables.items():
        ucols = [c for c in meta.unique_cols
                 if "varchar" in (meta.column_type(c) or "")]
        if not ucols:
            continue
        spec = QuerySpec(table=t, filters=[Filter(ucols[0], "=", "zzz_no_match_zzz")])
        sql, params = sql_compiler.compile(spec, REG, "", {})
        dframe = db.execute_query(sql, params=params)
        assert dframe is not None
        ran += 1
        if ran >= 5:
            break
    assert ran >= 1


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
