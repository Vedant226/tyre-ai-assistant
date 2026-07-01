"""Central query dispatcher — routes intent to handlers."""

from __future__ import annotations

from typing import Any

from intent_router import Intent, RouteResult, classify_intent
from tyre_parser import parse_query

from handlers.analytics import (
    handle_analytics_query,
    handle_count_query,
    handle_predictive_maintenance,
    handle_replacement_ranking,
)
from handlers.attributes import handle_tyre_attribute_query
from handlers.knowledge import (
    handle_follow_up,
    handle_general_query,
    handle_glossary,
    handle_greeting,
    handle_knowledge_query,
    handle_merged_knowledge,
    handle_recommendation_query,
)
from handlers.tyre_health import handle_tyre_comparison, handle_tyre_query


def dispatch_query(
    user_input: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    """
    Classify intent, parse parameters, and invoke the correct handler.
    Session dict keys: current_tyre_id, current_tyre_data, current_topic.
    """
    route = classify_intent(
        user_input,
        current_tyre_id=session.get("current_tyre_id"),
    )
    intent = route.intent
    session["last_intent"] = intent.value

    parsed = parse_query(
        user_input,
        intent.value,
        session.get("current_tyre_id"),
    )

    # Layer 3 — glossary (deterministic, after count/analytics excluded)
    if intent == Intent.GLOSSARY:
        glossary_response = handle_glossary(user_input, session)
        if glossary_response:
            return glossary_response
        intent = Intent.KNOWLEDGE

    if intent == Intent.ANALYTICS_COUNT:
        return handle_count_query(
            user_input,
            parsed.numbers,
            route.metadata.get("numbers"),
        )

    if intent == Intent.TYRE_HEALTH:
        tyre_ids = parsed.tyre_ids or (
            [route.metadata["tyre_id"]] if route.metadata.get("tyre_id") else []
        )
        if tyre_ids:
            return handle_tyre_query(tyre_ids[0], session, messages_history)
        return "🤔 Please provide a tyre ID — e.g. `show tyre 203`"

    if intent == Intent.TYRE_ATTRIBUTE:
        tyre_id = (
            parsed.tyre_ids[0] if parsed.tyre_ids
            else route.metadata.get("tyre_id")
        )
        if tyre_id:
            return handle_tyre_attribute_query(tyre_id, user_input)
        return "🤔 Please specify a tyre ID — e.g. `tyre 203 company name`"

    if intent == Intent.COMPARE:
        id1 = route.metadata.get("tyre_id_1") or (
            parsed.tyre_ids[0] if len(parsed.tyre_ids) >= 1 else None
        )
        id2 = route.metadata.get("tyre_id_2") or (
            parsed.tyre_ids[1] if len(parsed.tyre_ids) >= 2 else None
        )
        if id1 and id2:
            return handle_tyre_comparison(id1, id2, messages_history)
        return "🤔 Please specify two tyre IDs — e.g. `compare tyre 203 and 210`"

    if intent == Intent.PREDICTIVE:
        return handle_predictive_maintenance(session)

    if intent == Intent.REPLACEMENT_RANK:
        return handle_replacement_ranking(parsed.numbers, session)

    if intent == Intent.ANALYTICS:
        return handle_analytics_query(
            user_input, parsed.numbers, session, messages_history,
        )

    if intent == Intent.MERGED_KNOWLEDGE:
        tyre_id = (
            parsed.tyre_ids[0] if parsed.tyre_ids
            else route.metadata.get("tyre_id")
        )
        if tyre_id:
            return handle_merged_knowledge(
                tyre_id, user_input, session, messages_history,
            )
        return handle_knowledge_query(user_input, session, messages_history)

    if intent == Intent.RECOMMENDATION:
        return handle_recommendation_query(
            user_input, session, messages_history,
        )

    if intent == Intent.KNOWLEDGE:
        return handle_knowledge_query(user_input, session, messages_history)

    if intent == Intent.FOLLOWUP:
        return handle_follow_up(user_input, session, messages_history)

    if intent == Intent.GREETING:
        return handle_greeting(user_input)

    return handle_general_query(user_input, messages_history)
