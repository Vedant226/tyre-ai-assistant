"""Hermetic unit tests for the Universal Database Intelligence Engine (no DB).

Covers the security-critical pure logic with a STUB SchemaRegistry, so it runs
anywhere without the database:
  * sql_compiler — identifier allow-listing, op/agg allow-lists, LIMIT cap,
    FK-only joins, injection rejection, parameterization.
  * row_security.tenant_predicate — direct / via-FK / fail-closed.
  * query_spec.from_json — tolerant of junk LLM output.
  * entity_resolver — deterministic table selection, id->PK, count, follow-up.
  * db_authorization.capability_for_table — sensitive-table glob mapping.

Run:  python tests/test_universal_engine.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import db_authorization, row_security, sql_compiler
from access.query_spec import Filter, Join, QuerySpec
from access.schema_registry import FK, SchemaRegistry, TableMeta


# --------------------------------------------------------------------------
# A tiny in-memory registry (no INFORMATION_SCHEMA needed)
# --------------------------------------------------------------------------
def _stub_registry():
    engineers = TableMeta(
        name="engineers",
        columns={"id": "int", "name": "varchar", "tp_entity_id": "int",
                 "contact": "varchar", "city": "varchar", "is_active": "tinyint"},
        pk=["id"], tenant_col="tp_entity_id",
    )
    branches = TableMeta(
        name="tyre_dealer_branches",
        columns={"id": "int", "dealer_id": "int", "branch_name": "varchar",
                 "city": "varchar", "request_status": "varchar"},
        pk=["id"],
        fks=[FK("dealer_id", "tyre_dealers", "id")],
        tenant_via_fk=FK("dealer_id", "tyre_dealers", "id"),
        tenant_ref_column="entity_id",
    )
    dealers = TableMeta(
        name="tyre_dealers",
        columns={"id": "int", "company_name": "varchar", "entity_id": "int"},
        pk=["id"], tenant_col="entity_id",
    )
    public = TableMeta(   # a table with NO tenant path
        name="tyre_brands",
        columns={"id": "int", "brand_name": "varchar"}, pk=["id"],
    )
    tables = {t.name: t for t in (engineers, branches, dealers, public)}
    synonyms = {"engineers": ["engineer"], "tyre_dealers": ["dealer"],
                "tyre_dealer_branches": ["branch", "branches"],
                "tyre_brands": ["brand"]}
    return SchemaRegistry(tables, synonyms)


REG = _stub_registry()


class FakeUser:
    def __init__(self, scope_kind, entity_id=None):
        self.scope_kind = scope_kind
        self.entity_id = entity_id


# --------------------------------------------------------------------------
# sql_compiler — safety
# --------------------------------------------------------------------------
def test_lookup_is_parameterized():
    spec = QuerySpec(table="engineers", filters=[Filter("id", "=", 5)], limit=1)
    sql, params = sql_compiler.compile(spec, REG)
    assert "`engineers`" in sql and "`id` = :p0" in sql
    assert params == {"p0": 5} and "LIMIT 1" in sql


def test_unknown_table_rejected():
    try:
        sql_compiler.compile(QuerySpec(table="secrets"), REG)
        assert False, "should reject unknown table"
    except sql_compiler.SpecRejected:
        pass


def test_unknown_column_rejected():
    try:
        sql_compiler.compile(
            QuerySpec(table="engineers", filters=[Filter("ssn", "=", 1)]), REG)
        assert False, "should reject unknown column"
    except sql_compiler.SpecRejected:
        pass


def test_injection_identifier_rejected():
    for bad in ("engineers; DROP TABLE x", "engineers WHERE 1=1"):
        try:
            sql_compiler.compile(QuerySpec(table=bad), REG)
            assert False, f"should reject {bad!r}"
        except sql_compiler.SpecRejected:
            pass


def test_injection_in_column_rejected():
    try:
        sql_compiler.compile(
            QuerySpec(table="engineers", filters=[Filter("name; --", "=", "x")]), REG)
        assert False
    except sql_compiler.SpecRejected:
        pass


def test_illegal_operator_rejected():
    f = Filter("id", "BETWEEN", 1)            # not in OP_ALLOWLIST
    f.op = "BETWEEN"
    try:
        sql_compiler.compile(QuerySpec(table="engineers", filters=[f]), REG)
        assert False
    except sql_compiler.SpecRejected:
        pass


def test_limit_is_capped():
    sql, _ = sql_compiler.compile(QuerySpec(table="engineers", limit=10_000), REG)
    assert "LIMIT 200" in sql


def test_like_value_wrapped():
    spec = QuerySpec(table="engineers", filters=[Filter("city", "LIKE", "Jaipur")])
    sql, params = sql_compiler.compile(spec, REG)
    assert params["p0"] == "%Jaipur%"


def test_in_expands_params():
    spec = QuerySpec(table="engineers", filters=[Filter("id", "IN", [1, 2, 3])])
    sql, params = sql_compiler.compile(spec, REG)
    assert "IN (:p0_0, :p0_1, :p0_2)" in sql
    assert params == {"p0_0": 1, "p0_1": 2, "p0_2": 3}


def test_count_aggregate():
    spec = QuerySpec(table="engineers", agg="count",
                     filters=[Filter("is_active", "=", 1)])
    sql, _ = sql_compiler.compile(spec, REG)
    assert "COUNT(*) AS value" in sql


def test_group_by_aggregate():
    spec = QuerySpec(table="engineers", agg="count", group_by=["city"])
    sql, _ = sql_compiler.compile(spec, REG)
    assert "GROUP BY" in sql and "`city`" in sql


def test_join_requires_declared_fk():
    # branches -> tyre_dealers IS a declared FK -> allowed
    spec = QuerySpec(table="tyre_dealer_branches",
                     joins=[Join("tyre_dealers", "dealer_id", "id")])
    sql, _ = sql_compiler.compile(spec, REG)
    assert "JOIN `tyre_dealers`" in sql
    # A PK join (right side IS the joined table's primary key) is allowed even
    # without a declared FK — the planner relies on implicit FKs.
    pkjoin = QuerySpec(table="engineers", joins=[Join("tyre_dealers", "id", "id")])
    assert "JOIN `tyre_dealers`" in sql_compiler.compile(pkjoin, REG)[0]
    # But a join whose right column is NOT a primary key (and no FK) is rejected.
    bad = QuerySpec(table="engineers",
                    joins=[Join("tyre_dealers", "id", "company_name")])
    try:
        sql_compiler.compile(bad, REG)
        assert False, "non-PK, non-FK join must be rejected"
    except sql_compiler.SpecRejected:
        pass


def test_tenant_predicate_injected_into_where():
    spec = QuerySpec(table="engineers", filters=[Filter("id", "=", 5)])
    sql, params = sql_compiler.compile(
        spec, REG, " AND t.`tp_entity_id` = :scope_entity", {"scope_entity": 7})
    assert "t.`tp_entity_id` = :scope_entity" in sql
    assert params["scope_entity"] == 7


# --------------------------------------------------------------------------
# row_security — generalized tenant scoping
# --------------------------------------------------------------------------
def test_admin_unrestricted():
    sql, _, ok, why = row_security.tenant_predicate("engineers", FakeUser("all"), REG)
    assert ok and sql == "" and why == "unrestricted"


def test_direct_tenant_column():
    sql, params, ok, why = row_security.tenant_predicate(
        "engineers", FakeUser("organization", 25), REG)
    assert ok and why == "direct"
    assert "`tp_entity_id` = :scope_entity" in sql and params["scope_entity"] == 25


def test_via_fk_tenant_chain():
    sql, params, ok, why = row_security.tenant_predicate(
        "tyre_dealer_branches", FakeUser("organization", 3), REG)
    assert ok and why == "via_fk"
    assert "IN (SELECT `id` FROM `tyre_dealers` WHERE `entity_id` = :scope_entity)" in sql


def test_no_tenant_path_fails_closed():
    sql, _, ok, why = row_security.tenant_predicate(
        "tyre_brands", FakeUser("organization", 3), REG)
    assert not ok and why == "no_tenant_path" and sql.strip() == "AND 1=0"


def test_org_without_entity_fails_closed():
    sql, _, ok, why = row_security.tenant_predicate(
        "engineers", FakeUser("organization", None), REG)
    assert not ok and why == "no_entity"


def test_scope_none_blocked():
    sql, _, ok, why = row_security.tenant_predicate(
        "engineers", FakeUser("none"), REG)
    assert not ok and why == "blocked"


# --------------------------------------------------------------------------
# query_spec.from_json — tolerant parsing
# --------------------------------------------------------------------------
def test_from_json_minimal():
    spec = QuerySpec.from_json({"table": "engineers"})
    assert spec is not None and spec.table == "engineers"


def test_from_json_junk_returns_none():
    assert QuerySpec.from_json("not a dict") is None
    assert QuerySpec.from_json({"no_table": 1}) is None


def test_from_json_coerces_bad_op():
    spec = QuerySpec.from_json(
        {"table": "engineers", "filters": [{"col": "id", "op": "HACK", "val": 1}]})
    assert spec.filters[0].op == "="          # illegal op coerced to '='


def test_from_json_bad_limit_defaults():
    spec = QuerySpec.from_json({"table": "engineers", "limit": "lots"})
    assert isinstance(spec.limit, int)


# --------------------------------------------------------------------------
# entity_resolver — deterministic path (uses the stub registry via monkeypatch)
# --------------------------------------------------------------------------
def _resolver_with_stub():
    from access import entity_resolver
    entity_resolver.schema_registry.get = lambda: REG     # type: ignore
    return entity_resolver


def test_resolve_lookup_by_id():
    er = _resolver_with_stub()
    spec = er.resolve("show engineer 5", FakeUser("all"), None)
    assert spec.table == "engineers"
    assert any(f.col == "id" and f.val == 5 for f in spec.filters)
    assert spec.shape == "lookup"


def test_resolve_count():
    er = _resolver_with_stub()
    spec = er.resolve("how many engineers", FakeUser("all"), None)
    assert spec.table == "engineers" and spec.agg == "count"


def test_resolve_place_filter():
    er = _resolver_with_stub()
    spec = er.resolve("engineers in Jaipur", FakeUser("all"), None)
    assert any(f.col == "city" and f.op == "LIKE" for f in spec.filters)


def test_resolve_ambiguous_dealer_notes_assumption():
    er = _resolver_with_stub()
    spec = er.resolve("show dealer 12", FakeUser("all"), None)
    assert spec.table in ("tyre_dealers", "tyre_dealer_branches")


def test_resolve_followup_uses_active_entity():
    er = _resolver_with_stub()

    class Sess:
        active_entity_table = "engineers"
        active_entity_id = 5
    spec = er.resolve("what is his contact?", FakeUser("all"), Sess())
    assert spec is not None and spec.table == "engineers"
    assert any(f.val == 5 for f in spec.filters)


def test_resolve_chitchat_returns_none_or_no_table():
    er = _resolver_with_stub()
    # No entity noun, no follow-up context -> nothing to resolve.
    spec = er.resolve("tell me a joke", FakeUser("all"), None)
    assert spec is None


# --------------------------------------------------------------------------
# db_authorization.capability_for_table — sensitive-table mapping
# --------------------------------------------------------------------------
def test_capability_default_is_db_query():
    assert db_authorization.capability_for_table("engineers") == "db_query"


def test_capability_sensitive_exact():
    assert db_authorization.capability_for_table("claim_requests") == "claims"


def test_capability_sensitive_glob():
    assert db_authorization.capability_for_table("scrap_tyres_batch") == "scrap"
    assert db_authorization.capability_for_table("retreader_inventory") == "inventory"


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
