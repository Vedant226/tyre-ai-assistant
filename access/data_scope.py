"""DataScope — the row-level security primitive.

A DataScope answers one question: *for THIS user, which database rows are
they allowed to see?* It turns that answer into a SQL `WHERE` fragment that is
injected into the query at build time, so unauthorized rows are **never fetched
from the database** (we never fetch-then-filter in Python).

Kinds
-----
- ``unrestricted`` — administrator / "all" scope. No row filter.
- ``entity``       — organization scope. Rows whose vehicle belongs to the
                     user's transporter entity (``vehicles.tp_entity_id``).
- ``assigned``     — assigned scope. Rows for the user's assigned vehicles
                     and/or assigned tyres (OR-combined).
- ``blocked``      — no database access at all (guest / unknown). Emits a
                     ``1=0`` guard so that even a mis-wired call returns zero
                     rows. Authorization should reject these *before* SQL runs;
                     the guard is defense in depth.

Fail-closed: an organization user with no entity, or an assigned user with no
assignments, collapses to ``1=0`` (zero rows) rather than leaking everything.

The object is deliberately framework-agnostic and duck-typed: ``database.py``
only calls ``scope.where(alias)`` and never imports this module, so the data
layer stays decoupled from the access layer.
"""
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class DataScope:
    kind: str                                   # unrestricted|entity|assigned|blocked
    entity_id: Optional[int] = None
    vehicle_ids: Tuple[int, ...] = field(default_factory=tuple)
    tyre_ids: Tuple[int, ...] = field(default_factory=tuple)

    # ---- factories ----
    @classmethod
    def unrestricted(cls) -> "DataScope":
        return cls("unrestricted")

    @classmethod
    def blocked(cls) -> "DataScope":
        return cls("blocked")

    @classmethod
    def for_entity(cls, entity_id) -> "DataScope":
        try:
            eid = int(entity_id)
        except (TypeError, ValueError):
            return cls("blocked")
        return cls("entity", entity_id=eid)

    @classmethod
    def for_assigned(cls, vehicle_ids=(), tyre_ids=()) -> "DataScope":
        return cls(
            "assigned",
            vehicle_ids=tuple(int(v) for v in (vehicle_ids or ())),
            tyre_ids=tuple(int(t) for t in (tyre_ids or ())),
        )

    # ---- predicates ----
    @property
    def is_unrestricted(self) -> bool:
        return self.kind == "unrestricted"

    @property
    def is_blocked(self) -> bool:
        return self.kind == "blocked"

    # ---- SQL ----
    def where(self, alias: str = "t") -> Tuple[str, Dict]:
        """Return ``(sql_fragment, params)``.

        The fragment is either empty (no restriction) or begins with `` AND ``
        so it can be appended directly after a ``WHERE 1=1`` (or any existing
        predicate). Scope params are namespaced ``scope_*`` so they never
        collide with a caller's own params (min_nsd, tyre_id, limit, ...).

        ``alias`` is the table alias used by the host query (``t`` in the
        latest-snapshot queries, ``""`` for the single-row lookup).
        """
        prefix = f"{alias}." if alias else ""

        if self.kind == "unrestricted":
            return "", {}

        if self.kind == "entity":
            if self.entity_id is None:
                return " AND 1=0", {}        # fail closed
            return (
                f" AND {prefix}vehicle_id IN "
                f"(SELECT id FROM vehicles WHERE tp_entity_id = :scope_entity)",
                {"scope_entity": self.entity_id},
            )

        if self.kind == "assigned":
            clauses, params = [], {}
            if self.vehicle_ids:
                ph = ",".join(f":scope_v{i}" for i in range(len(self.vehicle_ids)))
                clauses.append(f"{prefix}vehicle_id IN ({ph})")
                params.update({f"scope_v{i}": v for i, v in enumerate(self.vehicle_ids)})
            if self.tyre_ids:
                ph = ",".join(f":scope_t{i}" for i in range(len(self.tyre_ids)))
                clauses.append(f"{prefix}tyre_id IN ({ph})")
                params.update({f"scope_t{i}": t for i, t in enumerate(self.tyre_ids)})
            if not clauses:
                return " AND 1=0", {}        # assigned scope, nothing assigned → fail closed
            return " AND (" + " OR ".join(clauses) + ")", params

        # blocked / unknown → fail closed
        return " AND 1=0", {}

    # ---- caching / audit ----
    def cache_key(self) -> str:
        """Stable identity so two users never share a cached result set."""
        return f"{self.kind}:{self.entity_id}:{self.vehicle_ids}:{self.tyre_ids}"

    def describe(self) -> str:
        if self.kind == "unrestricted":
            return "all records (no row restriction)"
        if self.kind == "entity":
            return f"organization entity #{self.entity_id}"
        if self.kind == "assigned":
            bits = []
            if self.vehicle_ids:
                bits.append(f"vehicles {list(self.vehicle_ids)}")
            if self.tyre_ids:
                bits.append(f"tyres {list(self.tyre_ids)}")
            return "assigned " + (" + ".join(bits) if bits else "(none)")
        return "no database access"
