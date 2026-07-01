"""Intelligent, per-session memory.

Keeps structured conversation state (active tyre/vehicle/topic, recent results)
plus a rich turn log, and compresses older turns into a compact summary so the
prompt never has to carry the whole history.

Session isolation: one SessionMemory per session id. It is created at login and
cleared at logout / timeout, so memory never leaks between users.
"""
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional


SHORT_TERM_TURNS = 20          # full-detail turns kept verbatim
SUMMARIZE_AFTER = 50           # start compressing once history exceeds this


@dataclass
class Turn:
    timestamp: str
    user_query: str
    assistant_response: str
    intent: str = ""
    entities: Dict[str, Any] = field(default_factory=dict)
    tyre_ids: List[str] = field(default_factory=list)
    vehicle_ids: List[str] = field(default_factory=list)
    context_used: str = ""
    confidence: str = ""


@dataclass
class SessionMemory:
    session_id: str
    user_id: str = "guest"
    language: str = "english"

    # ---- structured active state ----
    active_tyre: Optional[str] = None
    active_vehicle: Optional[str] = None
    active_fleet: Optional[str] = None
    # Universal engine: the last entity discussed in ANY table, so follow-ups
    # like "what is his contact?" resolve without re-stating the entity.
    active_entity_table: Optional[str] = None
    active_entity_id: Optional[Any] = None
    active_entity_row: Optional[Dict[str, Any]] = None
    current_topic: Optional[str] = None
    current_intent: Optional[str] = None
    last_report: Optional[str] = None
    last_analytics: Optional[str] = None
    last_comparison: Optional[Dict[str, Any]] = None
    last_recommendation: Optional[str] = None

    recent_db_results: List[Any] = field(default_factory=list)
    recent_ai_responses: List[str] = field(default_factory=list)
    recent_questions: List[str] = field(default_factory=list)

    history: List[Turn] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    # ---------- recording ----------
    def record_turn(self, turn: Turn):
        self.history.append(turn)
        self.current_intent = turn.intent or self.current_intent

        if turn.tyre_ids:
            self.active_tyre = turn.tyre_ids[-1]
        if turn.vehicle_ids:
            self.active_vehicle = turn.vehicle_ids[-1]

        self.recent_questions = (self.recent_questions + [turn.user_query])[-10:]
        self.recent_ai_responses = (
            self.recent_ai_responses + [turn.assistant_response[:400]]
        )[-10:]

        if len(self.history) > SUMMARIZE_AFTER:
            self._compress()

    # ---------- compression ----------
    def _compress(self):
        """Fold older turns into a compact summary, keep the recent tail."""
        keep = self.history[-SHORT_TERM_TURNS:]
        older = self.history[:-SHORT_TERM_TURNS]
        if not older:
            return

        topics = {}
        tyres = []
        for t in older:
            if t.intent:
                topics[t.intent] = topics.get(t.intent, 0) + 1
            tyres.extend(t.tyre_ids)

        self.summary = {
            "older_turns": len(older) + self.summary.get("older_turns", 0),
            "topics_discussed": sorted(
                set(list(self.summary.get("topics_discussed", [])) + list(topics))
            ),
            "tyres_discussed": sorted(
                set(self.summary.get("tyres_discussed", []) + tyres)
            ),
            "active_tyre": self.active_tyre,
            "current_topic": self.current_topic,
            "language": self.language,
        }
        self.history = keep

    # ---------- read views ----------
    def short_term(self, n: int = SHORT_TERM_TURNS) -> List[Turn]:
        return self.history[-n:]

    def summary_text(self) -> str:
        """Compact text block summarizing the session (for prompts / display)."""
        lines = []
        if self.active_tyre:
            lines.append(f"Active tyre: {self.active_tyre}")
        if self.active_vehicle:
            lines.append(f"Active vehicle: {self.active_vehicle}")
        if self.current_topic:
            lines.append(f"Current topic: {self.current_topic}")
        lines.append(f"Language: {self.language}")
        if self.summary:
            if self.summary.get("topics_discussed"):
                lines.append(
                    "Earlier discussion: "
                    + ", ".join(self.summary["topics_discussed"])
                )
            if self.summary.get("tyres_discussed"):
                lines.append(
                    "Tyres discussed: "
                    + ", ".join(str(t) for t in self.summary["tyres_discussed"])
                )
        return "\n".join(lines)

    # ---------- persistence (cross-refresh) ----------
    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe snapshot for persisting a guest session across refresh.

        Deliberately omits ``recent_db_results`` — it can hold DataFrames / raw
        DB rows that are not JSON-serializable and are cheap to recompute.
        """
        from dataclasses import asdict
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "language": self.language,
            "active_tyre": self.active_tyre,
            "active_vehicle": self.active_vehicle,
            "active_fleet": self.active_fleet,
            "active_entity_table": self.active_entity_table,
            "active_entity_id": self.active_entity_id,
            "active_entity_row": self.active_entity_row,
            "current_topic": self.current_topic,
            "current_intent": self.current_intent,
            "last_report": self.last_report,
            "last_analytics": self.last_analytics,
            "last_comparison": self.last_comparison,
            "last_recommendation": self.last_recommendation,
            "recent_ai_responses": list(self.recent_ai_responses),
            "recent_questions": list(self.recent_questions),
            "history": [asdict(t) for t in self.history],
            "summary": dict(self.summary),
        }

    def restore_from_dict(self, data: Dict[str, Any]) -> None:
        """Repopulate from a ``to_dict()`` snapshot, keeping this object's id."""
        if not data:
            return
        self.language = data.get("language", self.language)
        self.active_tyre = data.get("active_tyre")
        self.active_vehicle = data.get("active_vehicle")
        self.active_fleet = data.get("active_fleet")
        self.active_entity_table = data.get("active_entity_table")
        self.active_entity_id = data.get("active_entity_id")
        self.active_entity_row = data.get("active_entity_row")
        self.current_topic = data.get("current_topic")
        self.current_intent = data.get("current_intent")
        self.last_report = data.get("last_report")
        self.last_analytics = data.get("last_analytics")
        self.last_comparison = data.get("last_comparison")
        self.last_recommendation = data.get("last_recommendation")
        self.recent_ai_responses = list(data.get("recent_ai_responses", []))
        self.recent_questions = list(data.get("recent_questions", []))
        self.summary = dict(data.get("summary", {}))
        _turn_fields = {f.name for f in fields(Turn)}
        self.history = [
            Turn(**{k: v for k, v in t.items() if k in _turn_fields})
            for t in data.get("history", [])
            if isinstance(t, dict)
        ]

    def clear(self):
        """Wipe conversation state — used on logout / new session."""
        self.active_tyre = None
        self.active_vehicle = None
        self.active_fleet = None
        self.active_entity_table = None
        self.active_entity_id = None
        self.active_entity_row = None
        self.current_topic = None
        self.current_intent = None
        self.last_report = None
        self.last_analytics = None
        self.last_comparison = None
        self.last_recommendation = None
        self.recent_db_results.clear()
        self.recent_ai_responses.clear()
        self.recent_questions.clear()
        self.history.clear()
        self.summary.clear()
