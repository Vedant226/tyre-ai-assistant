"""UserContext — the single object that combines identity, subscription,
permissions and session memory, and is handed to the AI pipeline (via session
state) without the pipeline needing any change.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from access import permissions as perm
from access import subscriptions as subs
from access.data_scope import DataScope
from access.session_memory import SessionMemory


@dataclass
class UserContext:
    user_id: str
    name: str
    role: str
    plan: str
    session_id: str
    organization: str = ""
    company: str = ""
    entity_id: Optional[int] = None        # transporter/tenant id (vehicles.tp_entity_id)
    assigned_fleet: str = ""
    assigned_vehicles: List[int] = field(default_factory=list)
    assigned_tyres: List[int] = field(default_factory=list)
    language: str = "english"
    is_guest: bool = False
    session: Optional[SessionMemory] = None

    # ---- derived ----
    @property
    def permissions(self) -> List[str]:
        return perm.effective_capabilities(self.role, self.plan)

    @property
    def role_label(self) -> str:
        from access import config_loader
        return config_loader.roles().get(self.role, {}).get("label", self.role)

    @property
    def plan_label(self) -> str:
        return subs.plan_label(self.plan)

    def can(self, capability: str) -> bool:
        allowed, _ = perm.check_capability(self.role, self.plan, capability)
        return allowed

    @property
    def scope_kind(self) -> str:
        """The role's row-scoping strategy from roles.json ('all'/'organization'/
        'assigned'/'self'/'none')."""
        from access import config_loader
        return config_loader.roles().get(self.role, {}).get("scope", "none")

    def data_scope(self) -> DataScope:
        """Translate this user's role scope + assignments into a row-level
        DataScope. Fail-closed: an organization user with no entity, or an
        assigned user with no assignments, yields a zero-row scope rather than
        leaking data."""
        from access import config_loader
        strategy = (
            config_loader.data_access()
            .get("role_scope_strategy", {})
            .get(self.scope_kind, "blocked")
        )
        if strategy == "unrestricted":
            return DataScope.unrestricted()
        if strategy == "entity":
            if self.entity_id is None:
                return DataScope.blocked()
            return DataScope.for_entity(self.entity_id)
        if strategy == "assigned":
            return DataScope.for_assigned(
                self.assigned_vehicles, self.assigned_tyres
            )
        return DataScope.blocked()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_id": self.user_id,
            "name": self.name,
            "organization": self.organization,
            "company": self.company,
            "role": self.role,
            "role_label": self.role_label,
            "plan": self.plan,
            "plan_label": self.plan_label,
            "entity_id": self.entity_id,
            "scope": self.data_scope().describe(),
            "assigned_fleet": self.assigned_fleet,
            "assigned_vehicles": self.assigned_vehicles,
            "assigned_tyres": self.assigned_tyres,
            "language": self.language,
            "session_id": self.session_id,
            "permissions": self.permissions,
            "is_guest": self.is_guest,
        }
