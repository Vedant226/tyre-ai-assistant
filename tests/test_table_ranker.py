"""Phase-8 planner regression — the deterministic table ranker.

Verifies the success criteria directly against the live schema:
  * exact table names always win (beat synonyms);
  * aliases beat semantic similarity;
  * canonical business tables are preferred;
  * history/logs/uploads/backup chosen ONLY when explicitly requested;
  * ambiguous queries are flagged (planner asks, never guesses);
  * a literally-typed table name uses the exact fast-path (score 1000).

Run:  python tests/test_table_ranker.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from access import schema_registry, table_ranker

REG = schema_registry.get()


def top(q):
    c = REG.rank_tables(q)
    return c[0] if c else None


def amb(q):
    return table_ranker.is_ambiguous([(c.table, c.score) for c in REG.rank_tables(q)])


# --------------------------------------------------------------------------
# Exact name always wins (the headline bug class)
# --------------------------------------------------------------------------
def test_exact_name_beats_synonym():
    cases = {
        "vehicle_types": "vehicle_types",
        "vehicle types": "vehicle_types",
        "VehicleTypes": "vehicle_types",
        "vehicle-types": "vehicle_types",
        "tyre_details": "tyre_details",
        "show tyre_details": "tyre_details",
        "vehicle_sold_details": "vehicle_sold_details",
        "vehicle sold details": "vehicle_sold_details",
        "show vehicle sold details": "vehicle_sold_details",
        "tyre_models": "tyre_models",
        "tyre_brands": "tyre_brands",
        "vehicle_models": "vehicle_models",
        "vehicle_trailers": "vehicle_trailers",
        "show vehicle trailer": "vehicle_trailers",
        "inspection_details": "inspection_details",
        "wear_defects": "wear_defects",
        "wear_defects_uploads": "wear_defects_uploads",
        "show wear defects uploads": "wear_defects_uploads",
        "whatsapp_logs": "whatsapp_logs",
        "show whatsapp logs": "whatsapp_logs",
        "api_call_logs": "api_call_logs",
    }
    bad = []
    for q, expect in cases.items():
        t = top(q)
        if not t or t.table != expect:
            bad.append(f"{q!r} -> {t.table if t else None} (want {expect})")
    assert not bad, "exact/normalized name mismatches:\n  " + "\n  ".join(bad)


def test_exact_fast_path_scores_1000():
    for name in ["vehicle_types", "tyre_details", "whatsapp_logs",
                 "wear_defects_uploads", "api_call_logs"]:
        t = top(name)
        assert t.table == name and t.score == 1000 and t.tier == "exact", \
            f"{name}: {t}"


# --------------------------------------------------------------------------
# Synonym / alias beats semantic; canonical preferred
# --------------------------------------------------------------------------
def test_alias_and_canonical():
    assert top("vehicle").table == "vehicles"
    assert top("show all tyre data").table == "tyre_details"
    assert top("dealer").table == "tr_dealers"
    assert top("engineer").table == "engineers"


def test_vehicle_types_not_vehicles():
    # The exact regression reported: must NOT collapse to the canonical entity.
    assert top("vehicle_types").table == "vehicle_types"
    assert top("show vehicle types").table == "vehicle_types"


# --------------------------------------------------------------------------
# Negative bias: archive/log/upload only when explicitly requested
# --------------------------------------------------------------------------
def test_history_only_when_requested():
    # Plain entity -> current table, NOT the history/log.
    assert top("show tyre").table == "tyre_details"
    assert "history" not in top("show tyre").table
    assert "backup" not in top("show tyre").table
    # Explicitly requested -> the history table.
    assert top("show tyre history").table == "tyre_history_log"


def test_logs_only_when_requested():
    assert top("show whatsapp logs").table == "whatsapp_logs"
    assert top("show api logs").table == "api_call_logs"
    # A plain entity must not return a *_log table.
    assert not top("show vehicle").table.endswith("_log")


def test_uploads_demoted_unless_requested():
    # "wear defects" -> wear_defects, NOT wear_defects_uploads.
    assert top("show wear defects").table == "wear_defects"
    assert top("wear defects").table == "wear_defects"


# --------------------------------------------------------------------------
# Ambiguity -> ask, never silently guess
# --------------------------------------------------------------------------
def test_ambiguous_queries_flagged():
    for q in ["show customer 2", "show inspection uploads"]:
        a, opts = amb(q)
        assert a and len(opts) >= 2, f"{q} should be ambiguous, got {opts}"


def test_confident_queries_not_flagged():
    for q in ["vehicle_types", "show engineer 5", "list all dealer branches",
              "show pending claims", "show tyre history"]:
        a, _ = amb(q)
        assert not a, f"{q} should be confident, not ambiguous"


# --------------------------------------------------------------------------
# Specificity: more-covered table wins
# --------------------------------------------------------------------------
def test_specificity():
    assert top("list all dealer branches").table == "tyre_dealer_branches"
    assert top("show pending claims").table == "claim_requests"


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
