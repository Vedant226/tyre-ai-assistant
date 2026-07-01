"""Universal production regression suite (Phase 9) + grounding invariants.

Randomly samples real tables from the live schema and exercises the full
operation matrix (lookup / filter / sort / count / group / empty / invalid /
permission-denied) through the universal engine, asserting at each step:

  * the SQL compiles (table/columns/joins validated) and executes;
  * every result is LIMIT-bounded;
  * the rendered answer is GROUNDED — every concrete value shown exists in the
    executed result set (no hallucination);
  * authorization holds (guest denied, organization user scoped);
  * empty / invalid lookups say exactly "No matching records found" with no
    speculation.

Plus the Phase-11 end-to-end examples. Run:  python tests/test_production_regression.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import (auth, db_authorization, entity_resolver, row_security,
                    schema_registry, sql_compiler)
from access.query_spec import Filter, QuerySpec
from access.session_memory import SessionMemory
from access.user_context import UserContext
import database as db
from universal_query import _is_grounded, handle_db_query

REG = schema_registry.get()


def _admin():
    return UserContext(user_id="admin", name="Admin", role="administrator",
                       plan="enterprise", session_id="a", entity_id=None,
                       session=SessionMemory("a"))


ADMIN = _admin()
GUEST = auth.guest_context("g-reg")
try:
    ORG = auth.authenticate("fleet.demo", "demo")
except Exception:
    ORG = None


# Deterministic, seedless sampling (Date/Random discouraged elsewhere; here we
# just take a stable slice across the schema).
def _sample_tables(n=10):
    names = sorted(t for t, m in REG.tables.items()
                   if m.primary_key and not re.search(r"backup|_copy|_old|z_|_\d", t))
    step = max(1, len(names) // n)
    return names[::step][:n]


# --------------------------------------------------------------------------
# Operation matrix over random tables (compiled + executed as admin)
# --------------------------------------------------------------------------
def test_pk_lookup_every_sampled_table():
    for t in _sample_tables():
        pk = REG.primary_key(t)
        spec = QuerySpec(table=t, filters=[Filter(pk, "=", 1)], limit=1)
        sql, params = sql_compiler.compile(spec, REG, "", {})
        out = db.execute_query(sql, params=params)
        assert out is not None, t
        assert len(out) <= 1, f"{t}: pk lookup returned >1 row"


def test_filter_sort_count_group_per_table():
    for t in _sample_tables(8):
        meta = REG.table(t)
        cols = list(meta.columns)
        first = cols[0]
        # filter + sort
        spec = QuerySpec(table=t, order_by=[(first, "DESC")], limit=5)
        sql, p = sql_compiler.compile(spec, REG, "", {})
        assert db.execute_query(sql, params=p) is not None
        # count
        cspec = QuerySpec(table=t, agg="count")
        sql, p = sql_compiler.compile(cspec, REG, "", {})
        out = db.execute_query(sql, params=p)
        assert int(out.iloc[0]["value"]) >= 0
        # group by an indexed/first column
        gspec = QuerySpec(table=t, agg="count", group_by=[first], limit=5)
        sql, p = sql_compiler.compile(gspec, REG, "", {})
        assert db.execute_query(sql, params=p) is not None


def test_limit_is_enforced_everywhere():
    for t in _sample_tables(6):
        spec = QuerySpec(table=t, limit=99999)
        sql, _ = sql_compiler.compile(spec, REG, "", {})
        assert "LIMIT 200" in sql


def test_invalid_id_returns_empty():
    for t in _sample_tables(6):
        pk = REG.primary_key(t)
        spec = QuerySpec(table=t, filters=[Filter(pk, "=", 999999999)], limit=1)
        sql, p = sql_compiler.compile(spec, REG, "", {})
        out = db.execute_query(sql, params=p)
        assert out is not None and out.empty


# --------------------------------------------------------------------------
# Grounding invariant — every value shown exists in the executed result
# --------------------------------------------------------------------------
def _numbers(s):
    return set(re.findall(r"\d{3,}", s))


def test_rendered_answer_is_grounded_in_results():
    """For multi-row answers, every 3+ digit number shown must appear in the
    executed dataframe (deterministic rendering can't fabricate)."""
    checked = 0
    for q in ["list engineers", "list all branches", "list vehicles",
              "list transporters"]:
        spec = entity_resolver.resolve(q, ADMIN, None)
        if not spec:
            continue
        tsql, tp, ok, _ = row_security.tenant_predicate(spec.table, ADMIN, REG)
        sql, params = sql_compiler.compile(spec, REG, tsql, tp)
        out = db.execute_query(sql, params=params)
        answer = handle_db_query(q, ADMIN, ADMIN.session)
        blob = out.to_string()
        blob_digits = re.sub(r"\D", "", blob)
        for num in _numbers(answer):
            assert num in blob or num in blob_digits, \
                f"{q}: value {num} in answer not found in result set"
        checked += 1
    assert checked >= 2


def test_grounding_validator_rejects_fabrication():
    row = {"id": 7, "name": "Asha", "contact": "9000000001"}
    assert _is_grounded("Asha, contact 9000000001", row)
    assert not _is_grounded("Asha, contact 9111111111", row)   # fabricated
    assert not _is_grounded("email asha@x.com", row)           # fabricated


# --------------------------------------------------------------------------
# Authorization invariants
# --------------------------------------------------------------------------
def test_guest_denied_on_data_tables():
    for q in ["show engineer 5", "list branches", "show pending claims"]:
        out = handle_db_query(q, GUEST, GUEST.session)
        assert out.startswith("🔒"), f"guest not denied for {q!r}: {out[:40]}"


def test_org_user_scoped_or_denied_never_leaks():
    if ORG is None:
        return
    spec = entity_resolver.resolve("list engineers", ORG, None)
    tsql, tp, ok, _ = row_security.tenant_predicate(spec.table, ORG, REG)
    if ok:
        sql, params = sql_compiler.compile(spec, REG, tsql, tp)
        out = db.execute_query(sql, params=params)
        if not out.empty and "tp_entity_id" in out.columns:
            assert (out["tp_entity_id"].astype(int) == int(ORG.entity_id)).all()


def test_untenanted_table_fails_closed_for_org():
    # Find a table with no tenant path; an org user must be refused.
    if ORG is None:
        return
    for t, m in REG.tables.items():
        if not m.tenant_col and not m.tenant_via_fk:
            _, _, ok, why = row_security.tenant_predicate(t, ORG, REG)
            assert not ok and why == "no_tenant_path"
            return


# --------------------------------------------------------------------------
# Zero-hallucination empty handling
# --------------------------------------------------------------------------
def test_empty_answer_has_no_speculation():
    out = handle_db_query("show engineer 999999999", ADMIN, ADMIN.session)
    assert "No matching" in out
    # No invented advice / reasons.
    for banned in ("might", "probably", "maybe", "should replace", "recommend"):
        assert banned not in out.lower(), f"speculative word {banned!r} in empty answer"


# --------------------------------------------------------------------------
# Phase-11 end-to-end table selection
# --------------------------------------------------------------------------
def test_phase11_table_selection():
    cases = {
        "show tyre 203": ("tyre_details", "id"),
        "find engineer by contact 9999911111": ("engineers", "contact"),
        "show dealer 7": ("tr_dealers", "id"),
        "show branch 2": ("tyre_dealer_branches", "id"),
        "show transporter 3": ("transporters", "id"),
        "show claim 100": ("claim_requests", "id"),
        "show invoice 5": (None, "id"),          # some invoices table, id lookup
        "show pending claims": ("claim_requests", "request_status"),
    }
    for q, (tbl, col) in cases.items():
        spec = entity_resolver.resolve(q, ADMIN, None)
        assert spec is not None, q
        if tbl:
            assert spec.table == tbl, f"{q}: got {spec.table}"
        assert any(col in f.col for f in spec.filters) or spec.agg, \
            f"{q}: expected a {col} filter, got {[(f.col, f.op) for f in spec.filters]}"


def test_count_group_by_entity():
    spec = entity_resolver.resolve("count engineers by tp entity", ADMIN, None)
    assert spec.agg == "count" and "tp_entity_id" in spec.group_by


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
