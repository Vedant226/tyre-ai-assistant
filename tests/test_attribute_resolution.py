"""Hermetic unit tests for the Universal Attribute Resolution Engine (no DB).

Uses a stub SchemaRegistry so it runs anywhere. Proves the core promise: a
natural-language attribute maps to the RIGHT column with the RIGHT operator, and
the engine NEVER falls back to a primary-key lookup when an attribute (known or
unknown) was referenced.

Run:  python tests/test_attribute_resolution.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import attribute_resolver as ar
from access import entity_resolver as er
from access import schema_registry
from access.schema_registry import SchemaRegistry, TableMeta


def _stub():
    tyres = TableMeta(
        name="tyre_details",
        columns={"id": "int", "serial_no": "varchar", "tp_entity_id": "int",
                 "brand_id": "int", "avg_nsd": "decimal", "tyre_km": "int"},
        pk=["id"], tenant_col="tp_entity_id",
    )
    engineers = TableMeta(
        name="engineers",
        columns={"id": "int", "name": "varchar", "email": "varchar",
                 "contact": "varchar", "tp_entity_id": "int"},
        pk=["id"], unique_cols={"contact"}, tenant_col="tp_entity_id",
    )
    dealers = TableMeta(
        name="tyre_dealers",
        columns={"id": "int", "company_name": "varchar", "gst_number": "varchar",
                 "entity_id": "int"},
        pk=["id"], tenant_col="entity_id",
    )
    vehicles = TableMeta(
        name="vehicles",
        columns={"id": "int", "vehicle_no": "varchar", "tp_entity_id": "int"},
        pk=["id"], unique_cols={"vehicle_no"}, tenant_col="tp_entity_id",
    )
    tables = {t.name: t for t in (tyres, engineers, dealers, vehicles)}
    syn = {"tyre_details": ["tyre"], "engineers": ["engineer"],
           "tyre_dealers": ["dealer"], "vehicles": ["vehicle"]}
    reg = SchemaRegistry(tables, syn)
    schema_registry.get = lambda: reg     # monkeypatch for resolvers
    ar.resolve_column.cache_clear()
    return reg


REG = _stub()


class U:
    scope_kind = "all"
    entity_id = None


# --------------------------------------------------------------------------
# resolve_column — schema-aware mapping
# --------------------------------------------------------------------------
def test_serial_phrase_maps_to_column():
    assert ar.resolve_column("tyre_details", "serial number") == "serial_no"
    assert ar.resolve_column("tyre_details", "serial") == "serial_no"


def test_email_and_contact_aliases():
    assert ar.resolve_column("engineers", "email id") == "email"
    assert ar.resolve_column("engineers", "contact") == "contact"
    assert ar.resolve_column("engineers", "mobile") == "contact"


def test_unknown_field_returns_none():
    assert ar.resolve_column("tyre_details", "rfid") is None
    assert ar.resolve_column("tyre_details", "dot code") is None


def test_generic_token_does_not_false_match():
    # "code" alone must not match an unrelated *_code column.
    assert ar.resolve_column("engineers", "dot code") is None


# --------------------------------------------------------------------------
# extract_filters — value + operator
# --------------------------------------------------------------------------
def test_extract_serial():
    fs = ar.extract_filters("show tyre with serial number E1234567", "tyre_details")
    assert any(f.col == "serial_no" and f.op == "=" and f.val == "E1234567" for f in fs)


def test_extract_email_typed():
    fs = ar.extract_filters("engineer with email ravi@test.com", "engineers")
    assert any(f.col == "email" and f.val == "ravi@test.com" for f in fs)


def test_extract_contact():
    fs = ar.extract_filters("engineer whose contact is 9999911111", "engineers")
    assert any(f.col == "contact" and f.val == "9999911111" for f in fs)


def test_extract_plate_typed():
    fs = ar.extract_filters("find vehicle RJ14AB1234", "vehicles")
    assert any(f.col == "vehicle_no" and f.val == "RJ14AB1234" for f in fs)


def test_extract_gst_typed():
    fs = ar.extract_filters("dealer gst number 08ABCDE1234F1Z5", "tyre_dealers")
    assert any(f.col == "gst_number" and f.val.upper() == "08ABCDE1234F1Z5" for f in fs)


def test_string_value_not_pushed_onto_int_column():
    # brand_id is INT; "Michelin" must NOT become brand_id='Michelin'.
    fs = ar.extract_filters("tyre brand Michelin", "tyre_details")
    assert all(f.col != "brand_id" for f in fs)


def test_between_range():
    fs = ar.extract_filters("tyres with nsd between 2 and 5", "tyre_details")
    ops = {(f.col, f.op) for f in fs}
    assert ("avg_nsd", ">=") in ops and ("avg_nsd", "<=") in ops


def test_greater_than():
    fs = ar.extract_filters("tyres with km greater than 100000", "tyre_details")
    assert any(f.col == "tyre_km" and f.op == ">" for f in fs)


# --------------------------------------------------------------------------
# mentions_attribute_lookup — routing helper
# --------------------------------------------------------------------------
def test_mentions_attribute_true():
    for q in ["show tyre with serial number E1", "engineer email a@b.com",
              "find vehicle RJ14AB1234", "gst 08ABCDE1234F1Z5", "rfid 12"]:
        assert ar.mentions_attribute_lookup(q), q


def test_mentions_attribute_false():
    for q in ["show tyre 203", "list engineers", "how many dealers", "fleet summary"]:
        assert not ar.mentions_attribute_lookup(q), q


# --------------------------------------------------------------------------
# entity_resolver integration — attribute beats primary key
# --------------------------------------------------------------------------
def test_resolver_serial_not_id():
    spec = er.resolve("show tyre with serial number E1234567", U(), None)
    assert spec.table == "tyre_details"
    assert any(f.col == "serial_no" for f in spec.filters)
    assert all(f.col != "id" for f in spec.filters)


def test_resolver_contact_is_lookup_on_unique():
    spec = er.resolve("find engineer whose contact is 9999911111", U(), None)
    assert any(f.col == "contact" for f in spec.filters)
    assert spec.shape == "lookup"          # contact is unique -> single record


def test_resolver_bare_id_still_works():
    spec = er.resolve("show tyre 203", U(), None)
    assert any(f.col == "id" and f.val == 203 for f in spec.filters)


def test_resolver_unknown_field_no_id_fallback():
    # "RFID 12345" must NOT become id=12345.
    spec = er.resolve("find tyre by rfid 12345", U(), None)
    assert all(not (f.col == "id") for f in spec.filters)
    assert any("isn't available" in a for a in spec.assumptions)


def test_resolver_code_with_digits_no_id_fallback():
    # "claim INV-1023" must not extract id=1023 (no claim_number column here).
    spec = er.resolve("find engineer INV-1023", U(), None)
    assert all(f.col != "id" for f in spec.filters)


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
