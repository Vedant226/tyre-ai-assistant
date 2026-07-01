"""Knowledge, glossary, recommendations, follow-up, and general handlers."""

from __future__ import annotations

import random
import re
from typing import Any, Optional

from ai_client import ai_respond, clear_ai_cache
from cache_utils import TTLCache
from config import KNOWLEDGE_CACHE_TTL
from prompts import STRICT_GROUNDING_RULES, SYSTEM_IDENTITY
from rag_engine import search_knowledge
from rule_engine import apply_business_rules
from tyre_glossary import TYRE_GLOSSARY
from handlers.common import get_confidence_label, safe_get_tyre_data

_knowledge_cache = TTLCache(ttl_seconds=KNOWLEDGE_CACHE_TTL)

GLOSSARY_MAP = {
    "nsd": "nsd",
    "non skid depth": "nsd",
    "non-skid depth": "nsd",
    "tread depth": "nsd",
    "alignment": "alignment",
    "vehicle alignment": "alignment",
    "shoulder wear": "shoulder wear",
    "center wear": "center wear",
    "centre wear": "center wear",
    "radial": "radial tyre",
    "bias": "bias tyre",
    "bias tyre": "bias tyre",
    "tyre pressure": "tyre pressure",
    "over inflation": "over inflation",
    "under inflation": "under inflation",
}


def clear_knowledge_cache() -> None:
    _knowledge_cache.clear()


def handle_glossary(user_input: str, session: dict[str, Any]) -> Optional[str]:
    """Return glossary response or None if no match."""
    lower = user_input.lower().strip()
    for key, glossary_key in GLOSSARY_MAP.items():
        if key in lower:
            item = TYRE_GLOSSARY.get(glossary_key) or TYRE_GLOSSARY.get(
                glossary_key.replace(" tyre", "")
            )
            if not item and glossary_key == "radial tyre":
                item = TYRE_GLOSSARY.get("radial tyre")
            if not item and glossary_key == "bias tyre":
                item = TYRE_GLOSSARY.get("bias tyre")
            if item:
                session["current_topic"] = "knowledge"
                return f"""## 📖 {glossary_key.title()}

### Definition
{item.get("definition", "Not available").strip()}

### Why It Matters
{item.get("importance", "Not available").strip()}

🟢 **Confidence: High**
"""
    return None


def handle_knowledge_query(
    user_input: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    lower = user_input.lower().strip()

    quick_answers = {
        "nsd": _quick_nsd(),
        "alignment": _quick_alignment(),
        "shoulder wear": _quick_shoulder(),
        "radial": _quick_radial(),
        "bias": _quick_bias(),
    }

    for keyword, answer in quick_answers.items():
        if keyword in lower:
            session["current_topic"] = "knowledge"
            return answer

    cached = _knowledge_cache.get(f"know_{lower}")
    if cached:
        return cached

    # World-knowledge queries use general temperature
    world_signals = (
        "formula 1", "f1", "best tyre company", "best tire company",
        "who invented", "in india", "motorsport", "tyre burst", "tire burst",
    )
    intent = "general" if any(s in lower for s in world_signals) else "knowledge"

    prompt = f"""{user_input}

Answer clearly and accurately. Keep under 150 words.
Use your tyre/fleet expertise. Avoid generic filler sentences.
"""

    response = ai_respond(
        prompt,
        messages_history,
        intent=intent,
        use_cache=True,
    )
    response += "\n\n🟡 **Confidence: Medium**"
    _knowledge_cache.set(f"know_{lower}", response)
    session["current_topic"] = "knowledge"
    return response


def handle_recommendation_query(
    user_input: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    rag_context = ""
    try:
        rag_context = search_knowledge(user_input)
    except Exception:
        rag_context = ""

    extra_context = ""
    if rag_context:
        extra_context = f"\nKNOWLEDGE BASE:\n{rag_context}"

    if session.get("current_tyre_data") is not None:
        data = session["current_tyre_data"]
        if not data.empty:
            extra_context += (
                f"\nCURRENT TYRE CONTEXT:\n"
                f"- Tyre: #{data['tyre_id'].iloc[0]}\n"
                f"- NSD: {data['avg_nsd'].iloc[0]} mm\n"
                f"- Vehicle: {data['vehicle_id'].iloc[0]}\n"
            )

    session["current_topic"] = "recommendation"

    prompt = f"""{user_input}

Give practical, actionable advice. If tyre context is available,
tailor advice to that specific tyre — don't be generic.

{STRICT_GROUNDING_RULES}

## ✅ Recommendation
(Step-by-step advice)

## 📊 Expected Impact
(What improvement to expect)

## ⚠️ Common Mistakes
(1-2 pitfalls to avoid)
"""

    response = ai_respond(
        prompt,
        messages_history,
        extra_context=extra_context,
        intent="recommendation",
        use_cache=True,
    )
    source = "knowledge_base" if rag_context else "ai_reasoning"
    response += f"\n\n{get_confidence_label(source)}"
    return response


def handle_merged_knowledge(
    tyre_id: str,
    user_input: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    data = safe_get_tyre_data(tyre_id)
    tyre_context = ""

    if not data.empty:
        session["current_tyre_id"] = tyre_id
        session["current_tyre_data"] = data
        session["current_topic"] = "merged"

        avg_nsd = data["avg_nsd"].iloc[0]
        std_nsd = data["standard_nsd"].iloc[0]
        tyre_km = data["tyre_km"].iloc[0]
        nsd_used = std_nsd - avg_nsd
        wear_rate = (nsd_used / tyre_km * 1000) if tyre_km > 0 else 0
        rule = apply_business_rules("avg_nsd", avg_nsd)
        status = rule["status"] if rule else "Unknown"
        action = rule["action"] if rule else "Manual review"

        tyre_context = (
            f"TYRE DATA (verified):\n"
            f"- Tyre #{tyre_id}: NSD={avg_nsd}mm, Status={status}, "
            f"WearRate={wear_rate:.3f} mm/1k km, KM={tyre_km:,}\n"
            f"- Recommended action: {action}\n"
        )
    else:
        tyre_context = f"Tyre #{tyre_id} not found in database.\n"

    rag_context = ""
    try:
        rag_context = search_knowledge(user_input)
    except Exception:
        pass

    glossary_context = ""
    lower = user_input.lower()
    for term in TYRE_GLOSSARY:
        if term in lower:
            g = TYRE_GLOSSARY[term]
            glossary_context = (
                f'Glossary "{term}": {g.get("definition", "N/A").strip()}'
            )
            break

    extra_context = tyre_context + STRICT_GROUNDING_RULES
    if glossary_context:
        extra_context += f"\n{glossary_context}"
    if rag_context:
        extra_context += f"\nKNOWLEDGE:\n{rag_context}"

    prompt = f"""{user_input}

You have the tyre's actual data AND knowledge base information.
Combine them for a specific, tailored answer for this exact tyre.
Do not be generic — refer to actual numbers.
Do NOT claim root cause unless data supports it.

## 🛞 Tyre #{tyre_id} Situation
(Brief summary using actual data)

## ✅ Tailored Recommendation
(Specific advice for THIS tyre)

## 📊 Expected Outcome
(What will improve if they follow your advice)
"""

    response = ai_respond(
        prompt,
        messages_history,
        extra_context=extra_context,
        intent="merged_knowledge",
    )
    response += f"\n\n{get_confidence_label('database', not data.empty)}"
    return response


def handle_follow_up(
    user_input: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    lower = user_input.lower().strip()

    thanks = (
        "thanks", "thank you", "thx", "got it", "ok", "okay",
        "cool", "great", "nice", "perfect", "awesome", "wonderful",
    )
    if any(w in lower for w in thanks):
        return "You're welcome! 😊 Let me know if you need anything else."

    extra_context = ""
    has_tyre = False

    if session.get("current_tyre_data") is not None:
        data = session["current_tyre_data"]
        if not data.empty:
            has_tyre = True
            avg_nsd = data["avg_nsd"].iloc[0]
            std_nsd = data["standard_nsd"].iloc[0]
            tyre_km = data["tyre_km"].iloc[0]
            nsd_used = std_nsd - avg_nsd
            wear_rate = (nsd_used / tyre_km * 1000) if tyre_km > 0 else 0
            remaining = int(avg_nsd / wear_rate * 1000) if wear_rate > 0 else 0
            rule = apply_business_rules("avg_nsd", avg_nsd)

            extra_context += (
                f"\nCURRENT TYRE IN DISCUSSION (verified sensor data):\n"
                f"- Tyre #{data['tyre_id'].iloc[0]}\n"
                f"- Vehicle: {data['vehicle_id'].iloc[0]}\n"
                f"- NSD: {avg_nsd} mm (standard: {std_nsd} mm)\n"
                f"- KM: {tyre_km:,}\n"
                f"- Wear Rate: {wear_rate:.3f} mm/1k km\n"
                f"- Est. Remaining: ~{remaining:,} km\n"
                f"- Status: {rule['status'] if rule else 'Unknown'}\n"
                f"- Risk: {rule['risk'] if rule else 'Unknown'}\n"
                f"- Recommended Action: {rule['action'] if rule else 'Manual review'}\n"
                f"\n{STRICT_GROUNDING_RULES}\n"
            )

    if session.get("current_topic"):
        extra_context += f"\nActive topic: {session['current_topic']}\n"

    prompt = f"""{user_input}

The user is asking a follow-up. Use conversation history and tyre
context to answer coherently. "This" / "it" refers to the current tyre
if one is in context. Don't repeat what was already said — add NEW value.
If asked about replacement or safety, base answer strictly on tyre data.
"""

    response = ai_respond(
        prompt,
        messages_history,
        extra_context=extra_context,
        intent="followup",
    )
    label = get_confidence_label("database" if has_tyre else "ai_reasoning")
    response += f"\n\n{label}"
    return response


def handle_greeting(user_input: str) -> str:
    lower = user_input.lower().strip()

    if any(w in lower for w in ("who are you", "your name", "what are you")):
        return (
            "I'm **TyreBot** 🛞 — your AI-powered tyre "
            "management assistant!\n\n"
            "I analyze tyre health, track fleet risks, "
            "predict replacements, and give maintenance "
            "recommendations.\n\n"
            "**Try:**\n"
            "- `show tyre 203` — check a tyre\n"
            "- `compare tyre 203 and 210` — compare two\n"
            "- `which tyres will fail next month?` — predictions\n"
            "- `how many tyres have 0 NSD?` — fleet counts\n"
            "- `top 5 to replace first` — priority list"
        )

    if any(w in lower for w in ("what can you do", "help me", "help")):
        return (
            "Here's what I can do:\n\n"
            "🛞 **Tyre Lookup** — Health, NSD, wear, risk\n"
            "🔄 **Compare** — Side-by-side tyre comparison\n"
            "📊 **Analytics** — Fleet health overview\n"
            "🔢 **Count** — `how many tyres have 0 NSD?`\n"
            "🔮 **Predict** — Which tyres will fail soon\n"
            "🔧 **Rank** — Priority replacement list\n"
            "📘 **Knowledge** — Tyre concepts explained\n"
            "🌍 **General** — Any question!\n\n"
            "Just type naturally — I'll understand. 😊"
        )

    return random.choice([
        "Hey! 👋 How can I help with your fleet today?",
        "Hello! 😊 Ready to help. What do you need?",
        "Hi there! 👋 Ask me about any tyre or fleet analytics!",
    ])


def handle_general_query(
    user_input: str,
    messages_history: list[dict[str, str]],
) -> str:
    prompt = f"""{user_input}

Answer clearly and concisely.
If this relates to tyres or vehicles, use your expertise.
Otherwise, answer as a knowledgeable general assistant.
Be direct — avoid filler phrases. Keep under 150 words.
"""

    response = ai_respond(
        prompt,
        messages_history,
        intent="general",
        use_cache=True,
    )
    response += f"\n\n{get_confidence_label('general_ai')}"
    return response


def _quick_nsd() -> str:
    return """## 📐 NSD — Non-Skid Depth

NSD means the remaining tread depth of a tyre.

### Why It Matters
- Better grip
- Safer braking
- Lower skid risk

### Quick Rule
| NSD | Status |
|------|--------|
| >10 mm | ✅ Healthy |
| 5–10 mm | ⚠️ Monitor |
| 3–5 mm | 🟠 Replace Soon |
| <3 mm | 🔴 Replace Now |

🟢 **Confidence: High**
"""


def _quick_alignment() -> str:
    return """## 🚗 Vehicle Alignment

Vehicle alignment means adjusting wheel angles correctly.

### Benefits
✅ Even tyre wear  
✅ Better fuel efficiency  
✅ Improved handling  
✅ Longer tyre life

🟢 **Confidence: High**
"""


def _quick_shoulder() -> str:
    return """## 🔍 Shoulder Wear

Shoulder wear means tyre edges wear faster than center.

### Causes
- Under-inflation
- Bad alignment
- Heavy loading

🟢 **Confidence: High**
"""


def _quick_radial() -> str:
    return """## 🛞 Radial Tyre

Radial tyres have cords running perpendicular to travel direction.

### Benefits
✅ Better fuel efficiency  
✅ Longer life  
✅ Better road grip

🟢 **Confidence: High**
"""


def _quick_bias() -> str:
    return """## 🛞 Bias-Ply Tyre

Bias tyres have criss-cross ply layers.

🟢 **Confidence: High**
"""
