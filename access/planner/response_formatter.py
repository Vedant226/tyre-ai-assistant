"""
Response Formatter — turns query results into natural language.

Uses an LLM (if provided) to generate a human-readable explanation of the data.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from access.query_spec import QuerySpec
from access.auth import UserContext

logger = logging.getLogger(__name__)


class ResponseFormatter:
    """
    Format query results into a natural language response.

    If an AI function is provided, it generates a concise summary; otherwise,
    it falls back to a table representation.
    """

    def __init__(self, default_llm=None):
        self.default_llm = default_llm

    def format(
        self,
        query_spec: QuerySpec,
        rows: List[Dict[str, Any]],
        user_query: str,
        ai_fn=None,
        user_context: Optional[UserContext] = None,
    ) -> str:
        """
        Produce a natural language response from the rows.

        Args:
            query_spec: the original QuerySpec.
            rows: list of dicts (database rows).
            user_query: the original user question.
            ai_fn: optional callable (prompt, extra_context, ...) to generate explanation.
            user_context: optional for personalization.

        Returns:
            A markdown-formatted string.
        """
        if not rows:
            return "✅ No matching records found."

        # If there is an AI function, use it to generate a summary.
        if ai_fn is not None:
            try:
                summary = self._generate_ai_summary(query_spec, rows, user_query, ai_fn)
                return summary
            except Exception as e:
                logger.warning("AI summary failed: %s", e, exc_info=True)
                # fall through to table

        # Fallback: show as a table with a count.
        return self._table_response(rows, query_spec)

    def _generate_ai_summary(
        self,
        query_spec: QuerySpec,
        rows: List[Dict],
        user_query: str,
        ai_fn,
    ) -> str:
        """Generate an AI summary of the data."""
        # Build a compact representation of the data
        row_count = len(rows)
        sample = rows[:5]  # first 5 rows for context
        # Prepare a prompt that asks for a concise explanation
        prompt = f"""You are TyreBot, a data analyst.
The user asked: "{user_query}"
The query returned {row_count} rows.
Here is a sample of the data (first 5 rows):
{sample}

Provide a clear, concise summary in natural language. Highlight key findings, any patterns, and answer the user's original question directly. Use markdown for structure (bullet points, headings if needed). Keep it under 200 words.
"""
        # Use the AI function (assumes it takes messages or prompt)
        # We'll call ai_fn with a simple prompt.
        # In our app, ai_respond expects prompt, system_prompt, extra_context, etc.
        # We'll adapt: if ai_fn takes (prompt, ...) we'll just pass prompt.
        # To be safe, we'll call with a generic structure.
        try:
            # If ai_fn is the app's ai_respond, it expects (user_message, system_prompt, extra_context, temperature, use_cache)
            # We'll call with minimal args.
            response = ai_fn(prompt, temperature=0.3, use_cache=True)
            if response.startswith("⚠️") or response.startswith("⏳"):
                # If AI failed, fallback to table
                raise Exception("AI error")
            return response
        except Exception as e:
            logger.warning("AI call failed: %s", e)
            raise

    def _table_response(self, rows: List[Dict], query_spec: QuerySpec) -> str:
        """Render rows as a markdown table."""
        if not rows:
            return "✅ No matching records found."

        # Determine columns to display: from query_spec.columns if not "*", else all.
        cols = query_spec.columns
        if cols == ["*"] or not cols:
            # Use all keys from first row
            cols = list(rows[0].keys())

        # Build table
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join([" --- " for _ in cols]) + "|"
        lines = [header, sep]
        for row in rows[:20]:
            lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        if len(rows) > 20:
            lines.append(f"*... and {len(rows)-20} more rows*")
        result = f"**{len(rows)} row(s) found**\n\n" + "\n".join(lines)
        return result