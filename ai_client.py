"""Ollama client with strict/general temperature modes."""

from __future__ import annotations

import threading
from typing import Optional

import ollama

from config import (
    AI_CACHE_TTL,
    GENERAL_TEMPERATURE,
    INTENTS_GENERAL_MODE,
    INTENTS_STRICT_MODE,
    KNOWLEDGE_TEMPERATURE,
    MAX_CONTEXT_TURNS,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    STRICT_TEMPERATURE,
)
from cache_utils import TTLCache
from prompts import SYSTEM_IDENTITY

_ai_cache = TTLCache(ttl_seconds=AI_CACHE_TTL)


def temperature_for_intent(intent: str) -> float:
    """Choose temperature based on intent."""

    if intent in INTENTS_STRICT_MODE:
        return STRICT_TEMPERATURE

    if intent in INTENTS_GENERAL_MODE:
        return GENERAL_TEMPERATURE

    if intent in ("glossary", "knowledge"):
        return KNOWLEDGE_TEMPERATURE

    return STRICT_TEMPERATURE


def ollama_chat_with_timeout(
    messages: list[dict[str, str]],
    temperature: float = STRICT_TEMPERATURE,
) -> str:
    """Call Ollama with timeout protection."""

    result: dict[str, Optional[str]] = {
        "text": None,
        "error": None,
    }

    def _call() -> None:
        try:
            resp = ollama.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                options={
                    "temperature": temperature,
                    "num_predict": 220,
                },
            )

            result["text"] = (
                resp["message"]["content"].strip()
            )

        except Exception as exc:
            result["error"] = str(exc)

    # FIX 2 → daemon thread prevents thread leaks
    thread = threading.Thread(
        target=_call,
        daemon=True
    )

    thread.start()
    thread.join(timeout=OLLAMA_TIMEOUT_SECONDS)

    if thread.is_alive():
        return (
            "⏳ The AI model took too long to respond. "
            "Please try again — shorter questions "
            "usually get faster answers."
        )

    if result["error"]:
        return (
            f"⚠️ AI engine error: {result['error']}. "
            "Please try again in a moment."
        )

    return result["text"] or ""


def build_conversation_context(
    messages_history: list[dict[str, str]],
    system_prompt: Optional[str] = None,
    extra_context: Optional[str] = None,
) -> list[dict[str, str]]:
    """Build conversation memory for AI."""

    messages: list[dict[str, str]] = []

    system_text = system_prompt or SYSTEM_IDENTITY

    if extra_context:
        system_text += (
            f"\n\nAdditional Context:\n"
            f"{extra_context}"
        )

    messages.append({
        "role": "system",
        "content": system_text,
    })

    # Keep recent conversation
    recent = messages_history[
        -(MAX_CONTEXT_TURNS * 2):
    ]

    for msg in recent:
        messages.append({
            "role": msg["role"],

            # FIX 3 → improved context retention
            "content": msg["content"][:1200],
        })

    return messages


def ai_respond(
    user_message: str,
    messages_history: list[dict[str, str]],
    system_prompt: Optional[str] = None,
    extra_context: Optional[str] = None,
    temperature: Optional[float] = None,
    intent: Optional[str] = None,
    use_cache: bool = False,
) -> str:
    """Generate AI response with cache support."""

    # Auto temperature by intent
    if temperature is None and intent:
        temperature = temperature_for_intent(
            intent
        )

    if temperature is None:
        temperature = STRICT_TEMPERATURE

    # ----------------------------
    # FIX 1 → Context-aware cache
    # ----------------------------

    cache_key = None

    if use_cache:

        history_context = ""

        if messages_history:
            history_context = str(
                messages_history[-6:]
            )

        cache_key = f"ai_{hash((
            user_message,
            history_context,
            extra_context,
            temperature,
            intent
        ))}"

        cached = _ai_cache.get(cache_key)

        if cached is not None:
            return cached

    # Build messages
    messages = build_conversation_context(
        messages_history,
        system_prompt=system_prompt,
        extra_context=extra_context,
    )

    messages.append({
        "role": "user",
        "content": user_message,
    })

    response = ollama_chat_with_timeout(
        messages,
        temperature=temperature,
    )

    # Save cache
    if (
        use_cache
        and cache_key
        and not response.startswith(
            ("⚠️", "⏳")
        )
    ):
        _ai_cache.set(
            cache_key,
            response
        )

    return response


def clear_ai_cache() -> None:
    """Clear AI cache."""
    _ai_cache.clear()