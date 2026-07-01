"""Tyre attribute lookup — dynamic DB column resolution."""

from __future__ import annotations

import re
from typing import Optional

from database import ATTRIBUTE_COLUMN_MAP, get_tyre_attribute_value
from handlers.common import get_confidence_label


_ATTRIBUTE_DETECT = (
    ("company", ("company", "company name")),
    ("brand", ("brand",)),
    ("manufacturer", ("manufacturer", "make")),
    ("model", ("model", "type name")),
    ("vehicle", ("vehicle of", "vehicle", "vehicle id", "truck")),
    ("position", ("position", "wheel position", "axle")),
)


def detect_attribute_key(text: str) -> Optional[str]:
    lower = text.lower()
    for key, phrases in _ATTRIBUTE_DETECT:
        if any(p in lower for p in phrases):
            return key
    if re.search(r"\bname\b", lower) and "company" not in lower:
        return "company"
    return None


def _format_attribute_label(key: str) -> str:
    return {
        "company": "company / manufacturer",
        "brand": "brand",
        "manufacturer": "manufacturer",
        "model": "model",
        "vehicle": "vehicle",
        "position": "position",
    }.get(key, key)


def handle_tyre_attribute_query(tyre_id: str, user_text: str) -> str:
    attr_key = detect_attribute_key(user_text)
    if not attr_key:
        attr_key = "company"

    col, value, data = get_tyre_attribute_value(tyre_id, attr_key)
    label = _format_attribute_label(attr_key)

    if data.empty:
        return (
            f"❌ Tyre **#{tyre_id}** was not found in the database.\n\n"
            f"{get_confidence_label('database', False)}"
        )

    if col is None:
        aliases = ATTRIBUTE_COLUMN_MAP.get(attr_key, (attr_key,))
        return (
            f"I don't see **{label}** information for tyre **#{tyre_id}** "
            f"in the database.\n\n"
            f"Available attribute types I can look for include: "
            f"company, brand, manufacturer, model, vehicle, position.\n\n"
            f"*No matching column found (checked: {', '.join(aliases)}).*\n\n"
            f"{get_confidence_label('database', False)}"
        )

    if value is None:
        return (
            f"I found the **{col}** field for tyre **#{tyre_id}**, "
            f"but it has no value recorded.\n\n"
            f"{get_confidence_label('database', True)}"
        )

    display_col = col.replace("_", " ").title()
    return (
        f"## 🛞 Tyre #{tyre_id} — {display_col}\n\n"
        f"| Field | Value |\n|-------|-------|\n"
        f"| **{display_col}** | {value} |\n\n"
        f"{get_confidence_label('database', True)}\n\n"
        f"💡 *Type `show tyre {tyre_id}` for a full health report.*"
    )
