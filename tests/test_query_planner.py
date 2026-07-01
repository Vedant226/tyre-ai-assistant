"""Requirement-driven planner tests (Phase 3-6): output fields, filters,
relationship/join discovery, and the projection-vs-count distinction.

Run:  python tests/test_query_planner.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import entity_resolver, row_security, schema_registry, sql_compiler

REG = schema_registry.get()


class U:
    scope_kind = "all"
    entity_id = None


ADMIN = U()


def R(q):
    return entity_resolver.resolve(q, ADMIN, None)


def _runs(spec):
    tsql, tp, ok, _ = row_security.tenant_predicate(spec.table, ADMIN, REG)
    sql, params = sql_compiler.compile(spec, REG, tsql, tp)
    import database as db
    return sql, db.execute_query(sql, params=params)


# --------------------------------------------------------------------------
# Phase 3 — output field extraction (projection)
# --------------------------------------------------------------------------
def test_projection_of_field_of_entity():
    s = R("tell serial number of tyre 203")
    assert s.table == "tyre_details"
    assert s.columns == ["serial_no"]
    assert any(f.col == "id" and f.val == 203 for f in s.filters)
    assert s.agg is None                       # NOT a count
    sql, _ = _runs(s)
    assert "`serial_no`" in sql and "COUNT" not in sql.upper()


def test_projection_vehicle_id_single_table():
    s = R("vehicle id of tyre 207")
    assert s.table == "tyre_details" and s.columns == ["vehicle_id"]
    assert not s.joins


def test_projection_all_serial_numbers_not_count():
    s = R("tell all serial numbers")
    assert s.columns == ["serial_no"]
    assert s.agg is None and not s.filters
    sql, _ = _runs(s)
    assert "`serial_no`" in sql and "COUNT" not in sql.upper()


# --------------------------------------------------------------------------
# Phase 6 — relationship / join discovery
# --------------------------------------------------------------------------
def test_join_discovery_vehicle_number_of_tyre():
    s = R("vehicle number of tyre 207")
    assert s.table == "tyre_details"
    assert s.columns == ["vehicle_no"]
    assert len(s.joins) == 1
    j = s.joins[0]
    assert j.table == "vehicles" and j.left_col == "vehicle_id" and j.right_col == "id"
    sql, out = _runs(s)
    assert "JOIN `vehicles`" in sql and "`vehicle_no`" in sql
    assert out is not None


def test_entity_filtered_by_relation():
    # "inspection details OF tyre 207" -> inspection_details WHERE tyre_id=207.
    s = R("show inspection details of tyre 207")
    assert s.table == "inspection_details"
    assert any(f.col == "tyre_id" and f.val == 207 for f in s.filters)
    sql, out = _runs(s)
    assert "`inspection_details`" in sql and "`tyre_id`" in sql


# --------------------------------------------------------------------------
# "number of" must not become COUNT when part of an attribute name
# --------------------------------------------------------------------------
def test_attribute_number_is_not_count():
    for q in ["serial number of tyre 1", "vehicle number of tyre 1",
              "invoice number of dealer 1"]:
        s = R(q)
        if s:
            assert s.agg != "count", f"{q} wrongly became a count"


def test_real_count_still_counts():
    s = R("how many engineers")
    assert s.agg == "count"
    s2 = R("number of vehicles")
    assert s2.agg == "count"


# --------------------------------------------------------------------------
# Routing helper: relational queries with 'tyre' defer to the planner
# --------------------------------------------------------------------------
def test_relational_pattern_defers():
    for q in ["tell serial number of tyre 203", "vehicle number of tyre 207",
              "show inspection details of tyre 207", "tell all serial numbers"]:
        assert entity_resolver.has_relational_pattern(q), q
    # a plain tyre lookup must NOT be treated as relational
    assert not entity_resolver.has_relational_pattern("show tyre 203")
    assert not entity_resolver.has_relational_pattern("is tyre 210 okay")


# --------------------------------------------------------------------------
# Grounding: projected value comes from SQL (single column, single row)
# --------------------------------------------------------------------------
def test_projection_grounded():
    s = R("tell serial number of tyre 203")
    sql, out = _runs(s)
    assert out is not None
    if not out.empty:
        assert "serial_no" in out.columns and len(out.columns) == 1


# --------------------------------------------------------------------------
# DBIE: attribute-identifier relational + relationship traversal + report
# --------------------------------------------------------------------------
def test_field_of_attribute_identifier():
    # "avg nsd of serial number X" -> project avg_nsd WHERE serial_no=X.
    s = R("avg nsd of serial number ZFYBD89081")
    assert s.table == "tyre_details"
    assert s.columns == ["avg_nsd"]
    assert any("serial" in f.col and f.val == "ZFYBD89081" for f in s.filters)
    assert s.agg is None


def test_parent_entity_traversal():
    # "brand of tyre 203" joins the brand parent.
    s = R("brand of tyre 203")
    assert s.table == "tyre_details" and s.joins
    assert s.joins[0].table == "tyre_brands"
    sql, out = _runs(s)
    assert "JOIN `tyre_brands`" in sql
    # "model of tyre 203" -> tyre_models (NOT vehicle_models).
    s2 = R("model of tyre 203")
    assert s2.joins and s2.joins[0].table == "tyre_models"


def test_child_entity_traversal():
    for q, child in [("inspection of tyre 203", "inspection_details"),
                     ("claim of tyre 203", "claim_requests")]:
        s = R(q)
        assert s.table == child, f"{q} -> {s.table}"
        assert any(f.col == "tyre_id" and f.val == 203 for f in s.filters)


def test_complete_details_is_report():
    for q in ["complete details of tyre 203",
              "tell me everything about serial number ZFYBD89081"]:
        s = R(q)
        assert s is not None and s.report, f"{q} should be a report"


def test_report_is_grounded_multitable():
    from access.user_context import UserContext
    from access.session_memory import SessionMemory
    from universal_query import handle_db_query
    import re
    admin = UserContext(user_id="a", name="A", role="administrator",
                        plan="enterprise", session_id="a", entity_id=None,
                        session=SessionMemory("a"))
    out = handle_db_query("complete details of tyre 203", admin, admin.session)
    assert "Complete report" in out and "Source: live database" in out
    # base + at least one parent (brand/model) section present
    assert "Related records" in out or "Record" in out
    # no speculation words
    for w in ("might", "probably", "approximately", "estimate"):
        assert w not in out.lower()


# --------------------------------------------------------------------------
# Phase 11 — result validation + retry over ranked execution plans
# --------------------------------------------------------------------------
def test_alternative_plans_for_attribute_lookup():
    # A serial lookup yields ranked fallback tables that also carry serial_no.
    s = R("serial number ZFYBD89081")
    alts = entity_resolver.alternative_specs(s, REG)
    assert all(a.table != s.table for a in alts)
    for a in alts:
        assert REG.has_column(a.table, "serial_no")
        assert any(f.col == "serial_no" and f.val == "ZFYBD89081" for f in a.filters)
        # archives/history are excluded from fallbacks
        assert not any(x in a.table for x in ("backup", "history", "_dec", "_jan"))


def test_no_alternatives_for_lists_or_reports():
    assert entity_resolver.alternative_specs(R("list engineers"), REG) == []
    assert entity_resolver.alternative_specs(R("how many engineers"), REG) == []
    assert entity_resolver.alternative_specs(R("complete details of tyre 203"), REG) == []


def test_missing_identifier_exhausts_retry_to_no_match():
    from access.user_context import UserContext
    from access.session_memory import SessionMemory
    from universal_query import handle_db_query
    admin = UserContext(user_id="a", name="A", role="administrator",
                        plan="enterprise", session_id="z", entity_id=None,
                        session=SessionMemory("z"))
    out = handle_db_query("serial number ZZNOPE000111", admin, admin.session)
    assert "No matching" in out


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
