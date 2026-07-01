"""Fleet analytics, counts, predictive, and replacement handlers."""

from __future__ import annotations

import re
from typing import Any, Optional

from ai_client import ai_respond
from config import ANALYTICS_HARD_CAP, ANALYTICS_PAGE_SIZE
from database import count_tyres, get_fleet_total, get_tyres_sample
from prompts import FLEET_ANALYTICS_PROMPT, STRICT_GROUNDING_RULES, SYSTEM_IDENTITY
from rule_engine import apply_business_rules
from handlers.common import get_confidence_label, safe_get_tyres
from tyre_parser import ParsedNumbers


def _status_filter_from_text(text: str) -> Optional[str]:
    lower = text.lower()
    if "critical" in lower:
        return "critical"
    if any(w in lower for w in ("unhealthy", "risky", "worst", "bad", "unsafe")):
        return "unhealthy"
    if any(w in lower for w in ("healthy", "best", "good", "safe")):
        return "healthy"
    return None


def _count_by_business_status(text: str) -> Optional[tuple[int, str, int]]:
    """Count tyres by rule-derived status using DB fetch."""
    status_key = _status_filter_from_text(text)
    if not status_key or not any(
        w in text.lower() for w in ("how many", "count", "total", "number of")
    ):
        return None

    all_tyres = safe_get_tyres(limit=9999)
    if all_tyres.empty:
        return 0, status_key, 0

    status_map = {
        "critical": {"Critical"},
        "unhealthy": {"High Risk", "Critical"},
        "healthy": {"Healthy"},
    }
    target = status_map.get(status_key, set())
    matched = []
    for _, row in all_tyres.iterrows():
        rule = apply_business_rules("avg_nsd", row["avg_nsd"])
        if rule and rule["status"] in target:
            matched.append(row)

    return len(matched), status_key, len(all_tyres)


def handle_count_query(
    user_text: str,
    numbers: ParsedNumbers,
    parsed_raw_numbers: Optional[list[str]] = None,
) -> str:
    text = user_text.lower()

    # Status-based counts: critical / unhealthy
    status_count = _count_by_business_status(text)
    if status_count is not None:
        count, status_key, grand_total = status_count
        labels = {
            "critical": "critical status (NSD ≤ 3 mm per business rules)",
            "unhealthy": "unhealthy status (High Risk or Critical)",
            "healthy": "healthy status",
        }
        filter_desc = labels.get(status_key, status_key)
        pct = (count / grand_total * 100) if grand_total else 0

        result = f"## 📊 Tyre Count — {filter_desc.title()}\n\n"
        result += "| Metric | Value |\n|--------|-------|\n"
        result += f"| **Matching tyres** | **{count}** |\n"
        if grand_total:
            result += f"| **Fleet total** | {grand_total} |\n"
            result += f"| **Fleet %** | {pct:.1f}% |\n"
        result += f"\n{get_confidence_label('database', True)}"
        return result

    exact_nsd = numbers.nsd_exact
    max_nsd = numbers.nsd_max
    min_nsd = numbers.nsd_min

    if exact_nsd is None and max_nsd is None and min_nsd is None:
        if parsed_raw_numbers:
            if any(w in text for w in ("below", "under", "less than")):
                max_nsd = float(parsed_raw_numbers[-1])
            elif any(w in text for w in ("above", "over", "more than")):
                min_nsd = float(parsed_raw_numbers[-1])

    count = count_tyres(
        min_nsd=min_nsd,
        max_nsd=max_nsd,
        exact_nsd=exact_nsd,
    )
    grand_total = get_fleet_total()

    matched = get_tyres_sample(
        min_nsd=min_nsd,
        max_nsd=max_nsd,
        exact_nsd=exact_nsd,
        limit=10,
    )

    if count == 0:
        result = "📊 **No tyres found matching that criteria.**\n\n"
        if grand_total:
            result += f"Total tyres in fleet: **{grand_total}**\n\n"
        return result + get_confidence_label("database", True)

    if exact_nsd == 0.0:
        filter_desc = "with NSD = 0 mm (completely worn — no usable tread)"
    elif max_nsd is not None:
        filter_desc = f"with NSD below {max_nsd} mm"
    elif min_nsd is not None:
        filter_desc = f"with NSD above {min_nsd} mm"
    else:
        filter_desc = "matching your criteria"

    pct = (count / grand_total * 100) if grand_total else 0

    result = f"## 📊 Tyre Count — {filter_desc.title()}\n\n"
    result += "| Metric | Value |\n|--------|-------|\n"
    result += f"| **Matching tyres** | **{count}** |\n"
    if grand_total:
        result += f"| **Fleet total** | {grand_total} |\n"
        result += f"| **Fleet %** | {pct:.1f}% |\n"
    result += "\n"

    if not matched.empty:
        result += "### Sample Tyres (up to 10)\n\n"
        result += "| Tyre | Vehicle | NSD |\n|------|---------|-----|\n"
        for _, row in matched.iterrows():
            result += (
                f"| {row['tyre_id']} | {row['vehicle_id']} | "
                f"{row['avg_nsd']} mm |\n"
            )
        if count > 10:
            result += f"\n*...and {count - 10} more*\n"
        result += "\n💡 *Type `show tyre <ID>` for full details on any tyre*\n"

    result += f"\n{get_confidence_label('database', True)}"
    return result


def generate_fleet_analytics_ai(
    tyres_df,
    messages_history: list[dict[str, str]],
) -> str:
    try:
        total = len(tyres_df)
        risk_summary = {
            "Healthy": 0,
            "Moderate Wear": 0,
            "High Risk": 0,
            "Critical": 0,
        }
        details = []

        for _, row in tyres_df.iterrows():
            avg_nsd = row["avg_nsd"]
            rule = apply_business_rules("avg_nsd", avg_nsd)
            if rule:
                status = rule["status"]
                risk = rule["risk"]
                if status in risk_summary:
                    risk_summary[status] += 1
            else:
                status = "Unknown"
                risk = "Unknown"

            details.append({
                "tyre_id": row["tyre_id"],
                "vehicle_id": row["vehicle_id"],
                "avg_nsd": avg_nsd,
                "status": status,
                "risk": risk,
            })

        weights = {"Healthy": 100, "Moderate Wear": 60, "High Risk": 30, "Critical": 0}
        fleet_score = (
            sum(weights.get(d["status"], 50) for d in details) / total
            if total > 0 else 0
        )

        # Template-first grounded summary
        template = f"""## 🏢 Fleet Health: {fleet_score:.0f}/100

## 📊 Summary
Analyzed **{total}** tyres. Breakdown: {risk_summary["Healthy"]} Healthy, {risk_summary["Moderate Wear"]} Moderate Wear, {risk_summary["High Risk"]} High Risk, {risk_summary["Critical"]} Critical.

## 🚨 Priority Actions
"""
        if risk_summary["Critical"] > 0:
            template += f"- **Replace {risk_summary['Critical']} critical tyre(s) immediately** (NSD ≤ 3 mm)\n"
        if risk_summary["High Risk"] > 0:
            template += f"- Schedule inspection for **{risk_summary['High Risk']} high-risk tyre(s)**\n"
        if risk_summary["Critical"] == 0 and risk_summary["High Risk"] == 0:
            template += "- Continue routine monitoring — no immediate critical actions from this sample\n"

        template += """
## 💡 Insight
> Possible contributing factors for elevated wear may include alignment, pressure, or loading — but **current data cannot confirm root cause**. Review flagged tyres individually for maintenance history.

"""
        extra_context = f"""
FLEET DATA (verified — use ONLY this data):
- Total tyres analyzed: {total}
- Risk breakdown: {risk_summary}
- Fleet health score: {fleet_score:.0f}/100
- Sample tyres: {details[:5]}

{STRICT_GROUNDING_RULES}
"""

        ai_part = ai_respond(
            FLEET_ANALYTICS_PROMPT.format(fleet_score=fleet_score),
            messages_history,
            system_prompt=SYSTEM_IDENTITY,
            extra_context=extra_context,
            intent="analytics",
        )

        return template + ai_part

    except Exception as exc:
        return f"⚠️ Fleet analytics unavailable: {str(exc)}"


def handle_analytics_query(
    user_text: str,
    numbers: ParsedNumbers,
    session: dict[str, Any],
    messages_history: list[dict[str, str]],
) -> str:
    limit = numbers.limit or ANALYTICS_PAGE_SIZE
    limit = min(limit, ANALYTICS_HARD_CAP)

    min_nsd = numbers.nsd_min
    max_nsd = numbers.nsd_max
    text = user_text.lower()

    if max_nsd is None and min_nsd is None:
        if any(w in text for w in ("risky", "critical", "unhealthy", "bad", "worst", "urgent", "unsafe")):
            max_nsd = 8
        elif any(w in text for w in ("healthy", "best", "good", "safe")):
            min_nsd = 15

    tyres = safe_get_tyres(limit=limit, min_nsd=min_nsd, max_nsd=max_nsd)
    session["current_topic"] = "analytics"

    if tyres.empty:
        return "❌ No tyres matching your criteria."

    result = f"## 📊 Fleet Tyre Analytics (showing {len(tyres)})\n\n"
    result += "| # | Tyre ID | Vehicle | NSD (mm) | Status |\n"
    result += "|---|---------|---------|----------|--------|\n"

    emoji_map = {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴",
    }

    for idx, (_, row) in enumerate(tyres.iterrows(), 1):
        rule = apply_business_rules("avg_nsd", row["avg_nsd"])
        status = rule["status"] if rule else "Unknown"
        em = emoji_map.get(status, "❓")
        result += (
            f"| {idx} | {row['tyre_id']} | {row['vehicle_id']} | "
            f"{row['avg_nsd']} | {em} {status} |\n"
        )

    if len(tyres) >= limit:
        if limit >= ANALYTICS_HARD_CAP:
            result += (
                f"\n> *Showing {limit} results (maximum per query). "
                f"Narrow with NSD filters — e.g. `tyres below 3mm` or "
                f"`how many tyres have 0 NSD`*\n"
            )
        else:
            next_n = min(limit + 10, ANALYTICS_HARD_CAP)
            result += (
                f"\n> *Showing top {limit} results. "
                f"Ask for more with `top {next_n} risky tyres`*\n"
            )

    result += f"\n{get_confidence_label('database')}\n\n---\n\n"
    result += generate_fleet_analytics_ai(tyres, messages_history)
    return result


def handle_predictive_maintenance(session: dict[str, Any]) -> str:
    tyres = safe_get_tyres(limit=50, max_nsd=15)

    if tyres.empty:
        return "❌ No tyre data available for prediction."

    session["current_topic"] = "predictive"
    predictions = []

    for _, row in tyres.iterrows():
        avg_nsd = row["avg_nsd"]
        tyre_km = row["tyre_km"]
        std_nsd = row["standard_nsd"]

        nsd_used = std_nsd - avg_nsd
        wear_rate = (nsd_used / tyre_km * 1000) if tyre_km > 0 else 0

        nsd_to_critical = avg_nsd - 3.0
        if wear_rate > 0 and nsd_to_critical > 0:
            km_to_critical = int(nsd_to_critical / wear_rate * 1000)
            months_to_critical = round(km_to_critical / 3000, 1)
        elif nsd_to_critical <= 0:
            km_to_critical = 0
            months_to_critical = 0
        else:
            km_to_critical = 999999
            months_to_critical = 99

        predictions.append({
            "tyre_id": row["tyre_id"],
            "vehicle_id": row["vehicle_id"],
            "avg_nsd": avg_nsd,
            "wear_rate": wear_rate,
            "km_to_critical": km_to_critical,
            "months": months_to_critical,
        })

    predictions.sort(key=lambda x: x["months"])
    urgent = [p for p in predictions if p["months"] <= 3]

    result = "## 🔮 Predictive Maintenance Forecast\n\n"

    if not urgent:
        result += (
            "✅ **No tyres predicted to reach critical "
            "NSD in the next 3 months.**\n\n"
            "### Closest to Replacement\n\n"
        )
        show_list = predictions[:5]
    else:
        result += (
            f"⚠️ **{len(urgent)} tyre(s) predicted to "
            f"reach critical NSD within 3 months:**\n\n"
        )
        show_list = urgent[:15]

    result += (
        "| # | Tyre | Vehicle | NSD | Wear Rate | "
        "Est. KM Left | Est. Months |\n"
        "|---|------|---------|-----|-----------|"
        "-------------|-------------|\n"
    )

    for idx, p in enumerate(show_list, 1):
        if p["months"] <= 1:
            urgency = "🔴"
        elif p["months"] <= 2:
            urgency = "🟠"
        elif p["months"] <= 3:
            urgency = "⚠️"
        else:
            urgency = "🟢"

        result += (
            f"| {idx} | {p['tyre_id']} | {p['vehicle_id']} | "
            f"{p['avg_nsd']} mm | {p['wear_rate']:.3f} mm/1k km | "
            f"~{p['km_to_critical']:,} km | {urgency} {p['months']} mo |\n"
        )

    result += (
        "\n> *Estimates assume ~3,000 km/month per "
        "vehicle and current wear rate continues.*\n\n"
    )
    result += get_confidence_label("business_rules")
    return result


def handle_replacement_ranking(numbers: ParsedNumbers, session: dict[str, Any]) -> str:
    limit = numbers.limit or 5
    if numbers.raw_numbers:
        try:
            limit = int(numbers.raw_numbers[0])
        except (ValueError, IndexError):
            pass
    limit = min(limit, 50)

    tyres = safe_get_tyres(limit=50, max_nsd=10)

    if tyres.empty:
        return "✅ No tyres currently need replacement!"

    session["current_topic"] = "replacement"
    ranked = []

    for _, row in tyres.iterrows():
        avg_nsd = row["avg_nsd"]
        tyre_km = row["tyre_km"]
        std_nsd = row["standard_nsd"]

        nsd_used = std_nsd - avg_nsd
        wear_rate = (nsd_used / tyre_km * 1000) if tyre_km > 0 else 0
        priority_score = avg_nsd - (wear_rate * 2)

        rule = apply_business_rules("avg_nsd", avg_nsd)
        status = rule["status"] if rule else "Unknown"

        ranked.append({
            "tyre_id": row["tyre_id"],
            "vehicle_id": row["vehicle_id"],
            "avg_nsd": avg_nsd,
            "wear_rate": wear_rate,
            "status": status,
            "priority_score": priority_score,
        })

    ranked.sort(key=lambda x: x["priority_score"])
    ranked = ranked[:limit]

    emoji = lambda s: {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴",
    }.get(s, "❓")

    result = f"## 🔧 Top {limit} Tyres to Replace First\n\n"
    result += (
        "| Priority | Tyre | Vehicle | NSD | "
        "Wear Rate | Status |\n"
        "|----------|------|---------|-----|"
        "-----------|--------|\n"
    )

    for idx, r in enumerate(ranked, 1):
        result += (
            f"| {idx} | {r['tyre_id']} | {r['vehicle_id']} | "
            f"{r['avg_nsd']} mm | {r['wear_rate']:.3f} mm/1k km | "
            f"{emoji(r['status'])} {r['status']} |\n"
        )

    result += f"\n{get_confidence_label('business_rules')}"
    return result
