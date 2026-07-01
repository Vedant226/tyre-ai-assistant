"""Tyre health report and comparison handlers."""

from __future__ import annotations

from typing import Any, Callable, Optional

import pandas as pd

from ai_client import ai_respond
from prompts import STRICT_GROUNDING_RULES, SYSTEM_IDENTITY
from rule_engine import apply_business_rules
from handlers.common import get_confidence_label, safe_get_tyre_data


def generate_tyre_report(data: pd.DataFrame) -> tuple:
    tyre_id = data["tyre_id"].iloc[0]
    vehicle_id = data["vehicle_id"].iloc[0]
    position = data["position"].iloc[0]
    tyre_km = data["tyre_km"].iloc[0]
    avg_nsd = data["avg_nsd"].iloc[0]
    standard_nsd = data["standard_nsd"].iloc[0]
    odometer = data["vehicle_odometer"].iloc[0]

    tyre_rule = apply_business_rules("avg_nsd", avg_nsd)

    if tyre_rule:
        condition = tyre_rule["status"]
        risk = tyre_rule["risk"]
        action = tyre_rule["action"]
    else:
        condition = "Unknown"
        risk = "Unknown"
        action = "Manual review recommended"

    status_emoji = {
        "Healthy": "✅",
        "Moderate Wear": "⚠️",
        "High Risk": "🟠",
        "Critical": "🔴",
    }.get(condition, "❓")

    nsd_pct = (
        min(100, max(0, (avg_nsd / standard_nsd) * 100))
        if standard_nsd > 0 else 0
    )
    nsd_bar_filled = int(nsd_pct / 5)
    nsd_bar = "█" * nsd_bar_filled + "░" * (20 - nsd_bar_filled)

    nsd_used = standard_nsd - avg_nsd
    wear_rate = (nsd_used / tyre_km * 1000) if tyre_km > 0 else 0
    remaining_km = int(avg_nsd / wear_rate * 1000) if wear_rate > 0 else 0

    report = f"""## 🛞 Tyre Report — #{tyre_id}

| Parameter | Value |
|-----------|-------|
| **Vehicle** | {vehicle_id} |
| **Position** | {position} |
| **Tyre KM** | {tyre_km:,} km |
| **Odometer** | {odometer:,} km |

### Tyre Health

| Metric | Value |
|--------|-------|
| **Average NSD** | {avg_nsd} mm |
| **Standard NSD** | {standard_nsd} mm |
| **Remaining Life** | `{nsd_bar}` {nsd_pct:.0f}% |
| **Wear Rate** | {wear_rate:.3f} mm / 1,000 km |
| **Est. Remaining** | ~{remaining_km:,} km |

### Assessment

| | |
|---|---|
| **Status** | {status_emoji} {condition} |
| **Risk Level** | {risk} |

### 📋 Recommended Action

{action}

{get_confidence_label("database", True)}
"""
    return report, condition, risk, action, wear_rate, remaining_km


def generate_ai_tyre_analysis(
    data: pd.DataFrame,
    condition: str,
    risk: str,
    action: str,
    wear_rate: float,
    remaining_km: int,
    messages_history: list[dict[str, str]],
) -> str:
    tyre_id = data["tyre_id"].iloc[0]
    vehicle_id = data["vehicle_id"].iloc[0]
    avg_nsd = data["avg_nsd"].iloc[0]
    standard_nsd = data["standard_nsd"].iloc[0]
    tyre_km = data["tyre_km"].iloc[0]

    extra_context = f"""
TYRE SENSOR DATA (verified — use ONLY this data):
- Tyre ID: {tyre_id}
- Vehicle: {vehicle_id}
- Average NSD: {avg_nsd} mm (standard: {standard_nsd} mm)
- Kilometres: {tyre_km:,} km
- Wear rate: {wear_rate:.3f} mm / 1,000 km
- Estimated remaining: ~{remaining_km:,} km

BUSINESS RULE RESULT (verified — do NOT override):
- Condition: {condition}
- Risk: {risk}
- Action: {action}

{STRICT_GROUNDING_RULES}
"""

    prompt = f"""You are a senior tyre engineer reviewing tyre #{tyre_id} for a fleet manager.

Using ONLY the verified data provided, write a short expert briefing. Cover:
1. What the NSD and wear rate tell you about this tyre's real situation right now
2. Exactly when it becomes critical (km or timeframe) at current wear rate
3. The single most important action — be specific, not generic

Format your response as:

## 🤖 Engineer's Analysis
(2–3 sentences — expert, direct, no template phrases)

## ⏳ Projected Timeline
(One clear sentence on when critical threshold is reached)

## 💡 Action
(1–2 bullets — specific and actionable for THIS tyre)
"""

    return ai_respond(
        prompt,
        messages_history,
        system_prompt=SYSTEM_IDENTITY,
        extra_context=extra_context,
        intent="tyre_health",
    )


def handle_tyre_query(
    tyre_id: str,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    data = safe_get_tyre_data(tyre_id)

    if data.empty:
        return (
            f"❌ Tyre **#{tyre_id}** was not found "
            f"in the database.\n\n"
            f"Please double-check the ID and try again.\n\n"
            f"{get_confidence_label('database', False)}"
        )

    session["current_tyre_id"] = tyre_id
    session["current_tyre_data"] = data
    session["current_topic"] = "tyre_health"

    report, condition, risk, action, wear_rate, remaining_km = generate_tyre_report(data)
    ai_analysis = generate_ai_tyre_analysis(
        data, condition, risk, action, wear_rate, remaining_km, messages_history,
    )
    return report + "\n---\n\n" + ai_analysis


def handle_tyre_comparison(
    tyre_id_1: str,
    tyre_id_2: str,
    messages_history: list[dict[str, str]],
) -> str:
    data1 = safe_get_tyre_data(tyre_id_1)
    data2 = safe_get_tyre_data(tyre_id_2)

    errors = []
    if data1.empty:
        errors.append(f"Tyre #{tyre_id_1} not found")
    if data2.empty:
        errors.append(f"Tyre #{tyre_id_2} not found")

    if errors:
        return "❌ " + " | ".join(errors) + "\n\nPlease check the IDs."

    def tyre_stats(data: pd.DataFrame) -> dict:
        avg_nsd = data["avg_nsd"].iloc[0]
        std_nsd = data["standard_nsd"].iloc[0]
        km = data["tyre_km"].iloc[0]
        nsd_used = std_nsd - avg_nsd
        wear_rate = (nsd_used / km * 1000) if km > 0 else 0
        remaining = int(avg_nsd / wear_rate * 1000) if wear_rate > 0 else 0
        rule = apply_business_rules("avg_nsd", avg_nsd)
        return {
            "vehicle": data["vehicle_id"].iloc[0],
            "position": data["position"].iloc[0],
            "nsd": avg_nsd,
            "std_nsd": std_nsd,
            "km": km,
            "wear_rate": wear_rate,
            "remaining": remaining,
            "status": rule["status"] if rule else "Unknown",
            "risk": rule["risk"] if rule else "Unknown",
        }

    s1 = tyre_stats(data1)
    s2 = tyre_stats(data2)

    emoji = lambda s: {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴",
    }.get(s, "❓")

    better = tyre_id_1 if s1["nsd"] > s2["nsd"] else tyre_id_2

    result = f"""## 🔄 Tyre Comparison — #{tyre_id_1} vs #{tyre_id_2}

| Metric | #{tyre_id_1} | #{tyre_id_2} |
|--------|------------|------------|
| **Vehicle** | {s1["vehicle"]} | {s2["vehicle"]} |
| **Position** | {s1["position"]} | {s2["position"]} |
| **NSD** | {s1["nsd"]} mm | {s2["nsd"]} mm |
| **Standard NSD** | {s1["std_nsd"]} mm | {s2["std_nsd"]} mm |
| **Kilometres** | {s1["km"]:,} | {s2["km"]:,} |
| **Wear Rate** | {s1["wear_rate"]:.3f} mm/1k km | {s2["wear_rate"]:.3f} mm/1k km |
| **Est. Remaining** | ~{s1["remaining"]:,} km | ~{s2["remaining"]:,} km |
| **Status** | {emoji(s1["status"])} {s1["status"]} | {emoji(s2["status"])} {s2["status"]} |
| **Risk** | {s1["risk"]} | {s2["risk"]} |

### 🏆 Verdict

Tyre **#{better}** is in better condition based on NSD.

{get_confidence_label("database", True)}
"""

    extra_context = f"""
COMPARISON DATA (verified — ONLY use this):
Tyre #{tyre_id_1}: NSD={s1["nsd"]}mm, KM={s1["km"]}, Status={s1["status"]}, WearRate={s1["wear_rate"]:.3f}
Tyre #{tyre_id_2}: NSD={s2["nsd"]}mm, KM={s2["km"]}, Status={s2["status"]}, WearRate={s2["wear_rate"]:.3f}

{STRICT_GROUNDING_RULES}
"""

    ai_insight = ai_respond(
        f"Compare tyre #{tyre_id_1} vs #{tyre_id_2}. "
        "Which needs more urgent attention and why? "
        "Be direct and specific — 2-3 sentences, no filler.",
        messages_history,
        extra_context=extra_context,
        intent="compare",
    )

    return result + f"\n---\n\n## 🤖 Engineer's Comparison\n\n{ai_insight}"
