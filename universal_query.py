"""Universal query handler — the entry point app.py calls for ANY-table questions.

It chains the universal-engine pieces and is the ONLY place that touches all of
them together:

    resolve (NL -> QuerySpec)            access.entity_resolver
    authorize_table (capability + scope) access.db_authorization
    tenant_predicate (row-level security) access.row_security
    compile (-> safe parameterized SQL)  access.sql_compiler
    execute_query                        database
    format_db_answer (grounded output)   here

It is table-agnostic: there is no per-table branch anywhere in this file, so it
already supports every current table and any future one.

``ai_fn`` is the app's ``ai_respond`` passed in (so we reuse the tuned prompt /
language handling) without a circular import. When it is ``None`` (tests) the
handler degrades to deterministic formatting and no LLM is used.
"""
from __future__ import annotations

import json
import os
from typing import Optional

import pandas as pd

from access import db_authorization, entity_resolver, row_security, schema_registry
from access import sql_compiler
from database import execute_query


_MAX_TABLE_COLS = 8
_MAX_TABLE_ROWS = 25
_DEBUG = os.environ.get("TYREBOT_DEBUG", "") not in ("", "0", "false", "False")


def pipeline_trace(user_input: str, user, execute: bool = False) -> dict:
    """Phase-1 instrumentation: return the FULL, structured decision trace for a
    query without phrasing it through the LLM. Read-only — makes every routing,
    table-ranking, authorization, scoping and SQL decision visible for
    debugging. Used by the regression harness and by ``handle_db_query`` when
    ``TYREBOT_DEBUG`` is set."""
    tr: dict = {"query": user_input, "normalized": (user_input or "").strip().lower()}
    try:
        registry = schema_registry.get()
    except Exception as e:
        tr["error"] = f"schema unavailable: {e}"
        return tr
    toks = entity_resolver._content_tokens(user_input)
    tr["tokens"] = toks
    # Phase 9: full score breakdown — explains WHY each candidate scored what it
    # did (tier exact/alias/normalized/synonym/entity/column/semantic + modifiers).
    tr["candidate_tables"] = [
        {"table": c.table, "score": c.score, "tier": c.tier, "why": c.detail}
        for c in registry.rank_tables(user_input)[:6]
    ]
    spec = entity_resolver.resolve(user_input, user, None)
    if spec is None:
        tr["resolved"] = None
        return tr
    tr["selected_table"] = spec.table
    tr["requested_columns"] = spec.columns
    tr["filters"] = [{"col": f.col, "op": f.op, "val": f.val} for f in spec.filters]
    tr["joins"] = [{"table": j.table, "on": f"{j.left_col}={j.right_col}"}
                   for j in spec.joins]
    tr["agg"], tr["group_by"], tr["shape"] = spec.agg, spec.group_by, spec.shape
    tr["is_report"] = spec.report
    tr["confidence"] = (tr["candidate_tables"][0]["score"]
                        if tr.get("candidate_tables") else None)
    tr["fallback_plans"] = [a.table for a in
                            entity_resolver.alternative_specs(spec, registry)]
    tr["assumptions"] = spec.assumptions
    tr["needs_clarification"] = spec.needs_clarification
    tr["clarification_candidates"] = spec.candidates
    if spec.needs_clarification:
        return tr
    auth = db_authorization.authorize_table(user, spec.table)
    tr["capability"] = auth.capability
    tr["authorized"] = auth.allowed
    tr["auth_reason"] = auth.reason
    if not auth.allowed:
        return tr
    tsql, tparams, ok, why = row_security.tenant_predicate(spec.table, user, registry)
    tr["scope_ok"], tr["scope_reason"] = ok, why
    if not ok:
        return tr
    try:
        sql, params = sql_compiler.compile(spec, registry, tsql, tparams)
        tr["sql"], tr["params"] = sql, params
    except sql_compiler.SpecRejected as e:
        tr["sql_rejected"] = str(e)
        return tr
    if execute:
        try:
            df = execute_query(sql, params=params)
            tr["rows"] = 0 if df is None else len(df)
        except Exception as e:
            tr["exec_error"] = str(e)
    return tr


def handle_db_query(user_input: str, user, session=None, ai_fn=None) -> str:
    """Answer a natural-language question about any database table."""
    if _DEBUG:
        try:
            print("TYREBOT_TRACE " + json.dumps(
                pipeline_trace(user_input, user, execute=False), default=str))
        except Exception:
            pass
    try:
        registry = schema_registry.get()
    except Exception:
        return ("⚠️ The database schema is temporarily unavailable. "
                "Please try again in a moment.")

    spec = entity_resolver.resolve(user_input, user, session, ai_fn=ai_fn)
    if spec is None:
        return (
            "🤔 I couldn't tell which records you mean. Try naming the data, "
            "e.g. `show engineer 5`, `list branches in Jaipur`, or "
            "`how many active dealers`."
        )

    # Phase 3: if table selection was genuinely ambiguous, ask rather than guess.
    if spec.needs_clarification and spec.candidates:
        opts = "\n".join(f"- {c.replace('_', ' ')} (`{c}`)" for c in spec.candidates)
        return ("❓ That could refer to more than one set of records. Which did "
                f"you mean?\n\n{opts}\n\nReply with the one you want.")

    # 1. Capability + subscription + scope for THIS resolved table.
    auth = db_authorization.authorize_table(user, spec.table)
    if not auth.allowed:
        return auth.message or "🔒 You don't have access to that data."

    # 2. Row-level security predicate (fail closed on un-scopable tables).
    tenant_sql, tenant_params, ok, why = row_security.tenant_predicate(
        spec.table, user, registry
    )
    if not ok:
        return (
            "🔒 You don't have access to those records. Your account isn't "
            "linked to that data, or that table can't be scoped to your "
            "organization."
        )

    # DBIE: a "complete details" report traverses related tables (parents via FK,
    # children via back-ref) into one grounded engineering report.
    if spec.report:
        _remember_entity(session, spec, None)
        return _build_report(spec, user, registry, tenant_sql, tenant_params)

    # 3. Compile to safe, parameterized SQL.
    try:
        sql, params = sql_compiler.compile(spec, registry, tenant_sql, tenant_params)
    except sql_compiler.SpecRejected:
        return ("⚠️ I couldn't build a safe query for that. Try rephrasing, "
                "e.g. `show <thing> <id>` or `list <things> in <place>`.")

    # 4. Execute.
    try:
        df = execute_query(sql, params=params)
    except Exception:
        return "⚠️ The database is temporarily unavailable. Please try again."
    if df is None:
        df = pd.DataFrame()

    # 4b. RESULT VALIDATION + RETRY (Phase 11). If an attribute lookup found no
    # row, the identifier may live on another table — re-target the next-best
    # execution plan(s). Each fallback is independently authorized + row-scoped.
    if df.empty:
        for alt in entity_resolver.alternative_specs(spec, registry):
            if not db_authorization.authorize_table(user, alt.table).allowed:
                continue
            a_tsql, a_tp, a_ok, _ = row_security.tenant_predicate(alt.table, user, registry)
            if not a_ok:
                continue
            try:
                a_sql, a_params = sql_compiler.compile(alt, registry, a_tsql, a_tp)
                a_df = execute_query(a_sql, params=a_params)
            except Exception:
                continue
            if a_df is not None and not a_df.empty:
                alt.assumptions.append(f"Found on `{alt.table}` after retry.")
                spec, df = alt, a_df
                break

    # 5. Remember the entity for follow-ups ("his contact?").
    _remember_entity(session, spec, df)

    # 6. Grounded answer.
    return format_db_answer(user_input, spec, df, ai_fn=ai_fn)


# ---------------------------------------------------------------------------
def _remember_entity(session, spec, df):
    if session is None or df is None or df.empty:
        return
    # Only a single-row lookup identifies a specific entity.
    if spec.shape == "lookup" or len(df) == 1:
        try:
            pk_filter = next((f for f in spec.filters if f.op == "="), None)
            ent_id = pk_filter.val if pk_filter else None
            session.active_entity_table = spec.table
            session.active_entity_id = ent_id
            session.active_entity_row = {
                str(k): _scalar(v) for k, v in df.iloc[0].to_dict().items()
            }
            session.current_topic = spec.table.replace("_", " ")
        except Exception:
            pass


def _scalar(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    return str(v)


# Concrete value-like tokens an answer might fabricate: emails, multi-digit
# numbers, and mixed alphanumeric codes. Small generic numbers (1, 2) are ignored
# to avoid false rejections of ordinary prose.
import re as _re
_EMAIL = _re.compile(r"[\w.+\-]+@[\w\-]+\.[\w.\-]+")
_NUM = _re.compile(r"\d{3,}")
_CODE = _re.compile(r"\b(?=[a-z0-9\-/]*[a-z])(?=[a-z0-9\-/]*\d)[a-z0-9\-/]{4,}\b")


def _is_grounded(answer: str, row: dict) -> bool:
    """Phase 8 — every concrete value in ``answer`` must exist in the SQL row.

    Returns False (caller then uses the deterministic, provably-grounded output)
    if the model introduced a number/email/code that isn't in the record."""
    blob = " ".join(str(v) for v in row.values() if v is not None).lower()
    blob_digits = _re.sub(r"\D", "", blob)
    a = answer.lower()
    for tok in set(_EMAIL.findall(a)) | set(_CODE.findall(a)):
        if tok not in blob:
            return False
    for num in set(_NUM.findall(a)):
        # numbers may be reformatted (spaces, dashes) — compare digit-only.
        if num not in blob and num not in blob_digits:
            return False
    return True


# ---------------------------------------------------------------------------
def format_db_answer(user_input: str, spec, df: pd.DataFrame, ai_fn=None) -> str:
    label = spec.table.replace("_", " ")
    prefix = ""
    if spec.assumptions:
        prefix = "\n".join(f"ℹ️ {a}" for a in spec.assumptions) + "\n\n"
    interp = f"_Interpreted as: {spec.describe()}_"

    # ---- Aggregate / count ----
    if spec.agg and not spec.group_by:
        if df is None or df.empty:
            value = 0
        else:
            value = df.iloc[0].get("value", df.iloc[0, 0])
        verb = {"count": "", "avg": "average ", "sum": "total ",
                "min": "minimum ", "max": "maximum "}.get(spec.agg, "")
        return (f"{prefix}**{value}** {verb}{label}"
                f"{(' matching your filter' if spec.filters else '')}.\n\n{interp}"
                f"\n\n🟢 Source: live database")
    # Grouped aggregate ("count engineers by tp entity") -> a breakdown table.
    if spec.agg and spec.group_by:
        if df is None or df.empty:
            return f"{prefix}No matching {label} records found.\n\n{interp}"
        table_md, shown, total = _df_to_markdown(df)
        return (f"{prefix}**{label} {spec.agg} by {', '.join(spec.group_by)}** "
                f"({len(df)} groups):\n\n{table_md}\n\n{interp}"
                f"\n\n🟢 Source: live database")

    # ---- Empty: zero-hallucination policy — state the fact, nothing invented ----
    if df is None or df.empty:
        return f"{prefix}No matching {label} records found.\n\n{interp}"

    # ---- Single-row lookup: natural, grounded phrasing ----
    if spec.shape == "lookup" or len(df) == 1:
        row = df.iloc[0].to_dict()
        kv = "\n".join(f"- {k}: {_scalar(v)}" for k, v in row.items()
                       if _scalar(v) not in (None, ""))
        if ai_fn is not None:
            try:
                answer = ai_fn(
                    f"User asked: {user_input}\n\n"
                    "Answer the question using ONLY the record below. Quote "
                    "values exactly. If a requested field is missing, say you "
                    "don't have it. Do NOT invent anything.\n\n"
                    f"Record from `{spec.table}`:\n{kv}",
                    temperature=0.0,
                )
                # Phase 8: response validation — reject any answer that introduces
                # a concrete value (number/email/code) not present in the row.
                if (answer and not answer.startswith(("⚠️", "⏳"))
                        and _is_grounded(answer, row)):
                    return f"{prefix}{answer}\n\n🟢 Source: live database"
            except Exception:
                pass
        # Deterministic fallback (grounded by construction).
        return f"{prefix}**{label} record**\n{kv}\n\n🟢 Source: live database"

    # ---- Multi-row: deterministic markdown table (zero hallucination) ----
    table_md, shown_cols, total_cols = _df_to_markdown(df)
    note = ""
    if total_cols > shown_cols:
        note = f"\n\n_(showing {shown_cols} of {total_cols} columns)_"
    count_line = f"**{len(df)}** {label} record(s):"
    return f"{prefix}{count_line}\n\n{table_md}{note}\n\n{interp}\n\n🟢 Source: live database"


_REPORT_MAX_CHILDREN = 10
_SKIP_FK = {"tp_entity_id", "rt_entity_id", "owner_entity_id", "td_entity_id",
            "added_by_user_id", "updated_by_user_id", "added_by_id",
            "action_by_user_id", "trailer_id"}


def _build_report(spec, user, registry, tenant_sql, tenant_params) -> str:
    """Phase 6/10 — one unified, fully grounded report for an entity: its base
    row, parent records (via FK), and a count of related child records. Every
    value comes straight from SQL; nothing is invented. Each related table is
    independently authorized + row-scoped, so the report never leaks."""
    from access.query_spec import Filter, QuerySpec
    from access.schema_registry import _singular, _tokenize

    base = spec.table
    base_spec = QuerySpec(table=base, filters=list(spec.filters), limit=1,
                          shape="lookup")
    try:
        sql, params = sql_compiler.compile(base_spec, registry, tenant_sql, tenant_params)
        df = execute_query(sql, params=params)
    except Exception:
        return "⚠️ The database is temporarily unavailable. Please try again."
    if df is None or df.empty:
        return "No matching records found."

    row = df.iloc[0].to_dict()
    meta = registry.table(base)
    label = base.replace("_", " ")
    parts = [f"### Complete report — {label}\n"]

    # ---- base record ----
    kv = [f"- {k}: {_scalar(v)}" for k, v in row.items()
          if _scalar(v) not in (None, "") and not k.endswith("_url")]
    parts.append("**Record**\n" + "\n".join(kv[:18]))

    # ---- parents (FK columns -> the referenced record's descriptive fields) ----
    parent_lines = []
    for col, val in row.items():
        if not col.endswith("_id") or col in _SKIP_FK or col == registry.primary_key(base):
            continue
        sval = _scalar(val)
        if sval in (None, "", "0"):
            continue
        ent = col[:-3]
        target = _find_parent(ent, registry, base)
        if not target:
            continue
        if not db_authorization.authorize_table(user, target).allowed:
            continue
        pmeta = registry.table(target)
        desc = [c for c in pmeta.columns
                if any(t in c for t in ("name", "_no", "number", "brand",
                                        "model", "title", "company"))][:3]
        cols = desc or ["*"]
        pspec = QuerySpec(table=target, columns=cols,
                          filters=[Filter(registry.primary_key(target), "=", val)],
                          limit=1, shape="lookup")
        ptsql, ptp, pok, _ = row_security.tenant_predicate(target, user, registry)
        if not pok:
            continue
        try:
            psql, pparams = sql_compiler.compile(pspec, registry, ptsql, ptp)
            pdf = execute_query(psql, params=pparams)
        except Exception:
            continue
        if pdf is not None and not pdf.empty:
            vals = ", ".join(f"{c}: {_scalar(pdf.iloc[0][c])}" for c in pdf.columns
                             if _scalar(pdf.iloc[0][c]) not in (None, ""))
            parent_lines.append(f"- **{ent}** (`{target}`): {vals}")
    if parent_lines:
        parts.append("**Related records**\n" + "\n".join(parent_lines))

    # ---- children (tables that reference this entity) ----
    noun = spec.entity_noun or _singular(_tokenize(base)[0])
    child_col = noun + "_id"
    pk_val = row.get(registry.primary_key(base))
    child_lines = []
    children = [t for t, m in registry.tables.items()
                if child_col in m.columns and t != base
                and not _re.search(r"(backup|_copy|_\d|z_|_dec|_jan|snapshot|_bak)", t)]
    children.sort(key=lambda t: -registry.table(t).row_estimate)
    for t in children[:_REPORT_MAX_CHILDREN]:
        if not db_authorization.authorize_table(user, t).allowed:
            continue
        ctsql, ctp, cok, _ = row_security.tenant_predicate(t, user, registry)
        if not cok:
            continue
        cspec = QuerySpec(table=t, agg="count",
                          filters=[Filter(child_col, "=", pk_val)])
        try:
            csql, cparams = sql_compiler.compile(cspec, registry, ctsql, ctp)
            cdf = execute_query(csql, params=cparams)
            n = int(cdf.iloc[0]["value"]) if cdf is not None and not cdf.empty else 0
        except Exception:
            continue
        if n:
            child_lines.append(f"- {t.replace('_', ' ')}: **{n}**")
    if child_lines:
        parts.append("**Related activity**\n" + "\n".join(child_lines))

    return "\n\n".join(parts) + "\n\n🟢 Source: live database"


def _find_parent(ent: str, registry, base: str):
    """The table a base ``<ent>_id`` column references (brand -> tyre_brands)."""
    from access.schema_registry import _singular, _tokenize
    es = _singular(ent)
    best = None
    for c in registry.rank_tables(ent):
        toks = {_singular(t) for t in _tokenize(c.table)}
        if es in toks and registry.primary_key(c.table) and c.table != base:
            return c.table
    return best


def _df_to_markdown(df: pd.DataFrame):
    total_cols = len(df.columns)
    cols = list(df.columns)[:_MAX_TABLE_COLS]
    view = df[cols].head(_MAX_TABLE_ROWS)

    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    rows = []
    for _, r in view.iterrows():
        cells = []
        for c in cols:
            val = _scalar(r[c])
            cells.append("" if val is None else str(val).replace("|", "\\|")[:40])
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows), len(cols), total_cols
