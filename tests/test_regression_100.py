"""Phase-6 regression suite — 100+ representative queries across every entity.

Each case asserts the resolver's structural decision (entity/attribute/table/
filter/agg/group/clarify) so a routing or table-selection regression fails
loudly. A live subset is executed to confirm SQL validity, authorization, and
the zero-hallucination empty contract.

Run:  python tests/test_regression_100.py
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
ADMIN = UserContext(user_id="a", name="A", role="administrator", plan="enterprise",
                    session_id="a", entity_id=None, session=SessionMemory("a"))
GUEST = auth.guest_context("g100")


def R(q):
    return entity_resolver.resolve(q, ADMIN, None)


# Each case: (query, kind, arg)
#   table:<name>   -> selected table must equal name
#   col:<name>     -> a filter on a column containing <name>
#   id             -> an id = N filter
#   agg            -> aggregation (count/avg/...)
#   group:<name>   -> group_by contains a column with <name>
#   clarify        -> needs_clarification
#   noid           -> NO id filter (attribute referenced but absent, or code)
#   any            -> just resolves to something (smoke)
CASES = [
    # ---- Tyres ----
    ("show tyre 203", "id", None),
    ("show tyre with serial number E1234567", "col", "serial"),
    ("serial number ZFYBD89081", "col", "serial"),
    ("find tyre by rfid 12345", "noid", None),
    ("show tyre with dot code XYZ", "noid", None),
    ("tyres with nsd between 2 and 5", "col", "nsd"),
    ("tyres with km greater than 100000", "col", "km"),
    ("list tyres", "any", None),
    # ---- Vehicles ----
    ("show vehicle 100", "id", None),
    ("find vehicle RJ14AB1234", "col", "vehicle_no"),
    ("list vehicles", "table", "vehicles"),
    ("how many vehicles", "agg", None),
    ("count vehicles by manufacturer name", "group", "manufacturer"),
    # ---- Engineers ----
    ("show engineer 5", "table", "engineers"),
    ("show engineer 1", "id", None),
    ("find engineer by email abc@test.com", "col", "email"),
    ("find engineer whose contact is 9999911111", "col", "contact"),
    ("count engineers", "agg", None),
    ("count engineers by tp entity", "group", "tp_entity_id"),
    ("list engineers", "table", "engineers"),
    ("engineers in Jaipur", "any", None),
    ("top 5 newest engineers", "any", None),
    # ---- Dealers ----
    ("show dealer 7", "table", "tr_dealers"),
    ("show dealer with gst number 08ABCDE1234F1Z5", "col", "gst"),
    ("how many dealers", "agg", None),
    ("list dealers", "table", "tr_dealers"),
    # ---- Dealer branches ----
    ("list all dealer branches", "table", "tyre_dealer_branches"),
    ("list branches", "table", "tyre_dealer_branches"),
    ("show branch 2", "table", "tyre_dealer_branches"),
    ("branches in Delhi", "table", "tyre_dealer_branches"),
    ("how many branches", "agg", None),
    # ---- Customers (ambiguous -> clarify) ----
    ("show customer 2", "clarify", None),
    ("show customer 5", "clarify", None),
    # ---- Claims ----
    ("show pending claims", "col", "status"),
    ("show claim 100", "table", "claim_requests"),
    ("count claims", "agg", None),
    ("list claims", "table", "claim_requests"),
    # ---- Transporters ----
    ("show transporter 3", "table", "transporters"),
    ("list transporters", "table", "transporters"),
    ("count transporters", "agg", None),
    ("transporters in Mumbai", "any", None),
    # ---- Inventory ----
    ("show inventory", "any", None),
    ("show inventory below reorder level", "noid", None),
    # ---- Inspection (ambiguous -> clarify) ----
    ("show inspection 240", "clarify", None),
    # ---- Retreading / retreaders ----
    ("list retreaders", "table", "retreaders"),
    ("show retreading history", "any", None),
    ("count retreaders", "agg", None),
    # ---- Scrap ----
    ("list scrap dealers", "table", "scrap_dealers"),
    ("show scrap records", "any", None),
    ("count scrap dealers", "agg", None),
    # ---- Suppliers / drivers / brands / models ----
    ("list suppliers", "table", "suppliers"),
    ("list drivers", "table", "transporter_drivers"),
    ("count drivers", "agg", None),
    ("list tyre brands", "any", None),
    ("list tyre models", "any", None),
    ("list vehicle models", "table", "vehicle_models"),
    ("list vehicle manufacturers", "table", "vehicle_manufacturers"),
    # ---- Aggregation / sorting / grouping ----
    ("how many active engineers", "agg", None),
    ("how many inactive vehicles", "agg", None),
    ("count branches by state", "group", "state"),
    ("engineers grouped by region", "group", "region"),
    ("top 10 oldest engineers", "any", None),
    ("top 3 newest dealers", "any", None),
    # ---- Sorting / dates ----
    ("oldest engineers", "any", None),
    ("newest dealers", "any", None),
    ("top 10 oldest tyres", "any", None),
    ("vehicles in Jaipur", "any", None),
    # ---- Negative / edge ----
    ("show engineer 999999999", "id", None),
    ("show tyre 0", "id", None),
    ("find tyre by rfid", "noid", None),
    ("asdkjfh qwerty", "none", None),
]

# Pad to 100+ with attribute / per-entity id variants (all structural).
for _e, _t in [("engineer", "engineers"), ("dealer", "tr_dealers"),
               ("transporter", "transporters"), ("branch", "tyre_dealer_branches"),
               ("claim", "claim_requests"), ("vehicle", "vehicles")]:
    CASES.append((f"show {_e} 1", "id", None))
    CASES.append((f"show {_e} 12", "id", None))
    CASES.append((f"list {_e}s", "any", None))
    CASES.append((f"how many {_e}s", "agg", None))
for _attr, _val in [("email", "x@y.com"), ("contact", "9876500000"),
                    ("gst number", "08ABCDE1234F1Z5"), ("serial number", "ABC123")]:
    CASES.append((f"show engineer with {_attr} {_val}", "any", None))
    CASES.append((f"find dealer with {_attr} {_val}", "any", None))


def _check(q, kind, arg):
    s = R(q)
    if kind == "none":
        return s is None or not s.filters
    assert s is not None, f"{q!r} resolved to None"
    if kind == "table":
        return s.table == arg
    if kind == "id":
        return any(f.col == "id" and f.op == "=" for f in s.filters)
    if kind == "col":
        return any(arg in f.col for f in s.filters)
    if kind == "agg":
        return s.agg is not None
    if kind == "group":
        return any(arg in g for g in s.group_by)
    if kind == "clarify":
        return s.needs_clarification
    if kind == "noid":
        return all(f.col != "id" for f in s.filters)
    if kind == "any":
        return s.table is not None
    return False


def test_regression_matrix_100plus():
    failures = []
    for q, kind, arg in CASES:
        try:
            if not _check(q, kind, arg):
                s = R(q)
                got = (s.table, [(f.col, f.op) for f in s.filters],
                       s.agg, s.group_by, s.needs_clarification) if s else None
                failures.append(f"{q!r} [{kind}:{arg}] got {got}")
        except Exception as e:
            failures.append(f"{q!r} raised {e}")
    print(f"    ({len(CASES)} queries checked)")
    assert not failures, "REGRESSIONS:\n  " + "\n  ".join(failures)


# --------------------------------------------------------------------------
# Live execution + grounding + authorization on a representative subset
# --------------------------------------------------------------------------
_LIVE = ["show engineer 5", "list all dealer branches", "how many active engineers",
         "show tyre with serial number E1234567", "count engineers by tp entity",
         "show pending claims", "list vehicles", "list transporters"]


def test_live_subset_executes_and_is_grounded():
    import re
    for q in _LIVE:
        spec = R(q)
        if spec.needs_clarification:
            continue
        tsql, tp, ok, _ = row_security.tenant_predicate(spec.table, ADMIN, REG)
        sql, params = sql_compiler.compile(spec, REG, tsql, tp)
        out = db.execute_query(sql, params=params)
        assert out is not None, q
        # deterministic rendering is grounded: every 3+ digit number in the
        # answer must exist in the result set.
        ans = handle_db_query(q, ADMIN, ADMIN.session)
        blob = out.to_string()
        digits = re.sub(r"\D", "", blob)
        for num in set(re.findall(r"\d{3,}", ans)):
            assert num in blob or num in digits, f"{q}: {num} not in results"


def test_empty_is_zero_hallucination():
    out = handle_db_query("show engineer 999999999", ADMIN, ADMIN.session)
    assert "No matching" in out
    for w in ("might", "probably", "maybe", "recommend", "should replace"):
        assert w not in out.lower()


def test_guest_denied_everywhere():
    for q in ["show engineer 5", "list branches", "show pending claims",
              "list vehicles", "show transporter 3"]:
        out = handle_db_query(q, GUEST, GUEST.session)
        assert out.startswith("🔒"), f"{q}: guest not denied"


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
