"""Query Orchestrator — the unified entry point for all user queries.

This module orchestrates the entire pipeline from natural language to
database results and natural language response. It uses the semantic planner,
execution planner, SQL compiler, and database executor.

It is designed as an orchestrator only — it delegates all actual work to
the existing production modules. It does not duplicate any logic.

If the semantic planning fails, it falls back to the legacy entity resolver.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

from intent_router import Intent, classify_intent, is_db_intent
from access.schema_registry import SchemaRegistry
from access.planner.semantic_planner import SemanticPlanner, SemanticPlan
from access.planner.execution_planner import ExecutionPlanner, ExecutionPlannerError
from access.query_spec import QuerySpec
from access.sql_compiler import compile as compile_sql, SpecRejected
from database import execute_query
from access.entity_resolver import resolve as entity_resolve
from access.planner.response_formatter import ResponseFormatter
from access.auth import UserContext

logger = logging.getLogger(__name__)


class QueryOrchestrator:
    """
    The main orchestrator for the universal query pipeline.

    Dependencies are injected; no internal instantiation of heavy objects.
    """

    def __init__(
        self,
        semantic_planner: SemanticPlanner,
        execution_planner: ExecutionPlanner,
        schema_registry: SchemaRegistry,
        response_formatter: ResponseFormatter,
        intent_router=None,  # optional, if not provided we use classify_intent directly
        entity_resolver_fallback=None,  # legacy resolver
        logger=None,
        debug_mode: bool = False,
    ):
        self.semantic_planner = semantic_planner
        self.execution_planner = execution_planner
        self.schema_registry = schema_registry
        self.response_formatter = response_formatter
        self.intent_router = intent_router or classify_intent
        self.entity_resolver = entity_resolver_fallback or entity_resolve
        self.logger = logger or logging.getLogger(__name__)
        self.debug_mode = debug_mode

    def process(
        self,
        user_query: str,
        user_context: Optional[UserContext] = None,
        session=None,
        ai_fn=None,  # optional LLM function for response formatting
    ) -> Optional[str]:
        """
        Process a user query through the pipeline.

        Returns a natural language response string, or None if the query is not
        a database query (so the caller can handle it via existing flows).

        Raises:
            Exception: if something critical fails and no fallback is possible.
        """
        # ---------- TEMPORARY DEBUG: STEP 3 ----------
        print("\n" + "=" * 80)
        print("QUERY ORCHESTRATOR STARTED")
        print("User Query:", user_query)
        print("=" * 80)

        start_time = time.time()
        self.logger.info("Processing query: %s", user_query[:80])

        # 1. Classify intent
        route = self.intent_router(user_query)

        # ---------- REPLACED DEBUG BLOCK ----------
        print("\n" + "=" * 80)
        print("AFTER INTENT ROUTER")
        print("TYPE(route):", type(route))
        print("repr(route):", repr(route))

        try:
            print("route.intent:", route.intent)
        except Exception as e:
            print("route.intent ERROR:", e)

        try:
            print("route.confidence:", route.confidence)
        except Exception as e:
            print("route.confidence ERROR:", e)

        try:
            print("route.metadata:", route.metadata)
        except Exception as e:
            print("route.metadata ERROR:", e)

        print("=" * 80)

        intent = route.intent
        self.logger.debug("Intent: %s, confidence: %.2f", intent, route.confidence)

        # 2. Decide if this is a DB query
        # ---------- NEW DEBUG PRINTS BEFORE DB INTENT CHECK ----------
        print("VALUE OF intent =", intent)
        print("RESULT OF _is_db_intent =", self._is_db_intent(intent))

        if not self._is_db_intent(intent):
            self.logger.debug("Non-DB intent, returning None for caller to handle")
            # STEP 7: add print before return None
            print("\nRETURNING NONE")
            print("Reason: Non-DB intent detected")
            print("=" * 80)
            return None

        # 3. Attempt semantic planning
        plan: Optional[SemanticPlan] = None
        semantic_error: Optional[Exception] = None
        try:
            plan = self.semantic_planner.build_plan(user_query, context=route.metadata)
        except Exception as e:
            semantic_error = e
            self.logger.warning("Semantic planner failed: %s", e, exc_info=True)
            # STEP 8: replace logging with print + traceback + raise
            print("\nEXCEPTION INSIDE QUERY ORCHESTRATOR (Semantic Planner)")
            import traceback
            traceback.print_exc()
            raise  # re-raise to propagate

        # ---------- TEMPORARY DEBUG: STEP 4 ----------
        print("\nSEMANTIC PLAN CREATED")
        print(plan)
        print("=" * 80)

        # 4. If plan is None or requires clarification, handle
        if plan is None:
            if self.debug_mode:
                # This return will be handled later; we add print in the final return section.
                # For now, we add a print before returning the debug error.
                print("\nRETURNING (Semantic plan None, debug mode)")
                return self._format_semantic_error(user_query, semantic_error)
            else:
                self.logger.info("Falling back to entity resolver (no plan)")
                print("\nRETURNING (Falling back to entity resolver - plan is None)")
                return self._fallback_to_entity_resolver(user_query, user_context, session, ai_fn)
        if plan.requires_clarification:
            print("\nRETURNING (Clarification required)")
            return f"🔍 {plan.clarification_prompt}"

        # 5. Generate QuerySpec via ExecutionPlanner
        qspec: Optional[QuerySpec] = None
        execution_error: Optional[Exception] = None
        try:
            qspec = self.execution_planner.generate(plan)
        except ExecutionPlannerError as e:
            execution_error = e
            self.logger.warning("Execution planner failed: %s", e, exc_info=True)

        # ---------- TEMPORARY DEBUG: STEP 5 ----------
        print("\nEXECUTION PLAN CREATED")
        print(qspec)
        print("=" * 80)

        if qspec is None:
            if self.debug_mode:
                print("\nRETURNING (Execution plan None, debug mode)")
                return self._format_execution_error(plan, execution_error)
            else:
                print("\nRETURNING (Falling back to entity resolver - qspec is None)")
                return self._fallback_to_entity_resolver(user_query, user_context, session, ai_fn)

        # 6. Compile SQL (with tenant filtering)
        try:
            tenant_sql, tenant_params = self._get_tenant_filter(user_context)
            sql, params = compile_sql(
                qspec,
                registry=self.schema_registry,
                tenant_sql=tenant_sql,
                tenant_params=tenant_params,
            )
        except SpecRejected as e:
            self.logger.warning("SQL compiler rejected spec: %s", e)
            if self.debug_mode:
                print("\nRETURNING (SQL compiler rejected, debug mode)")
                return self._format_sql_error(qspec, e)
            else:
                print("\nRETURNING (SQL compiler rejected)")
                return f"⚠️ I couldn't generate a valid query: {e}"

        # ---------- TEMPORARY DEBUG: STEP 6 ----------
        print("\nSQL GENERATED")
        print(sql)
        print("=" * 80)

        # 7. Execute the query
        try:
            self.logger.debug("Executing SQL: %s", sql)
            df = execute_query(sql, params=params)
            rows = df.to_dict(orient="records") if not df.empty else []
            self.logger.info("Query returned %d rows", len(rows))
        except Exception as e:
            self.logger.error("Database execution failed: %s", e, exc_info=True)
            if self.debug_mode:
                print("\nRETURNING (DB error, debug mode)")
                return self._format_db_error(sql, params, e)
            else:
                print("\nRETURNING (DB error)")
                return f"❌ Database error: {e}"

        # 8. If zero rows: in debug mode, we proceed to formatting; otherwise fallback to entity resolver
        if not rows:
            if self.debug_mode:
                # Proceed to formatting with empty rows
                self.logger.debug("Zero rows returned; continuing with formatting in debug mode")
            else:
                self.logger.info("Zero rows, falling back to entity resolver")
                print("\nRETURNING (Zero rows, fallback)")
                return self._fallback_to_entity_resolver(user_query, user_context, session, ai_fn)

        # 9. Format the response
        try:
            response = self.response_formatter.format(
                query_spec=qspec,
                rows=rows,
                user_query=user_query,
                ai_fn=ai_fn,
                user_context=user_context,
            )
        except Exception as e:
            self.logger.error("Response formatting failed: %s", e, exc_info=True)
            # Fallback to a plain table representation
            response = self._plain_table_response(qspec, rows)

        elapsed = time.time() - start_time
        self.logger.info("Query processed in %.3f seconds", elapsed)

        # Debug logging: log plan, qspec, sql, params if debug_mode
        if self.debug_mode:
            self.logger.debug("Semantic Plan: %s", json.dumps(self._plan_to_dict(plan), indent=2, default=str))
            self.logger.debug("QuerySpec: %s", json.dumps(self._qspec_to_dict(qspec), indent=2, default=str))
            self.logger.debug("SQL: %s", sql)
            self.logger.debug("Params: %s", params)
            self.logger.debug("Execution time: %.3f seconds", elapsed)

        # ---------- TEMPORARY DEBUG: STEP 9 ----------
        print("\nRETURNING RESPONSE")
        print("Type:", type(response))
        print("Content:", response)
        print("=" * 80)
        return response

    def _is_db_intent(self, intent: Intent) -> bool:
        """Return True if the intent likely requires database access."""
        # All intents except knowledge, general, greeting, glossary are DB
        non_db = {intent.GREETING, intent.KNOWLEDGE, intent.GENERAL, intent.GLOSSARY}
        if intent in non_db:
            return False
        return True

    def _get_tenant_filter(self, user_context: Optional[UserContext]) -> tuple:
        """Return (tenant_sql_fragment, tenant_params) for row-level security."""
        if user_context is None or not hasattr(user_context, "data_scope"):
            return "", {}
        try:
            scope = user_context.data_scope()
            if scope is None:
                return "", {}
            frag, params = scope.where("t")  # alias as 't' (the primary table)
            return frag, params
        except Exception as e:
            self.logger.warning("Could not get tenant filter: %s", e)
            return "", {}

    def _fallback_to_entity_resolver(
        self,
        user_query: str,
        user_context: Optional[UserContext] = None,
        session=None,
        ai_fn=None,
    ) -> Optional[str]:
        """Use the legacy entity resolver to produce a QuerySpec and then execute."""
        try:
            spec = self.entity_resolver(user_query, user=user_context, session=session, ai_fn=ai_fn)
            if spec is None:
                return "❌ I couldn't understand that question. Please rephrase."
            # If spec has needs_clarification, return that
            if spec.needs_clarification:
                return f"🔍 {spec.candidates}"
            # Compile and execute the spec (similar to above but using spec directly)
            # We'll reuse the same process: compile, execute, format
            tenant_sql, tenant_params = self._get_tenant_filter(user_context)
            sql, params = compile_sql(
                spec,
                registry=self.schema_registry,
                tenant_sql=tenant_sql,
                tenant_params=tenant_params,
            )
            df = execute_query(sql, params=params)
            rows = df.to_dict(orient="records") if not df.empty else []
            if not rows:
                return "❌ No matching records found."
            # Format with the same formatter
            return self.response_formatter.format(
                query_spec=spec,
                rows=rows,
                user_query=user_query,
                ai_fn=ai_fn,
                user_context=user_context,
            )
        except Exception as e:
            self.logger.error("Entity resolver fallback failed: %s", e, exc_info=True)
            return f"❌ I couldn't process that query: {e}"

    def _plain_table_response(self, qspec: QuerySpec, rows: List[Dict]) -> str:
        """Simple fallback when formatter fails: show as table."""
        if not rows:
            return "No data found."
        # Build a markdown table
        cols = list(rows[0].keys())
        header = "| " + " | ".join(cols) + " |"
        sep = "|" + "|".join([" --- " for _ in cols]) + "|"
        lines = [header, sep]
        for row in rows[:20]:  # cap
            lines.append("| " + " | ".join(str(row.get(c, "")) for c in cols) + " |")
        if len(rows) > 20:
            lines.append(f"*... and {len(rows)-20} more rows*")
        return "\n".join(lines)

    # -----------------------------------------------------------------------
    # Debug mode error formatters
    # -----------------------------------------------------------------------
    def _format_semantic_error(self, user_query: str, exception: Optional[Exception]) -> str:
        """Return a detailed error message for Semantic Planner failure."""
        msg = "❌ Semantic Planner Error\n\n"
        if exception:
            msg += f"**Exception:** `{type(exception).__name__}: {exception}`\n\n"
            # Include full traceback in debug output (optional) but we'll include the exception string.
        msg += f"**Query:** {user_query}\n"
        if exception:
            import traceback
            msg += f"\n**Traceback:**\n```\n{traceback.format_exc()}\n```"
        return msg

    def _format_execution_error(self, plan: SemanticPlan, exception: Optional[Exception]) -> str:
        """Return a detailed error message for Execution Planner failure."""
        msg = "❌ Execution Planner Error\n\n"
        if exception:
            msg += f"**Exception:** `{type(exception).__name__}: {exception}`\n\n"
        msg += "**Semantic Plan:**\n"
        msg += f"```\n{json.dumps(self._plan_to_dict(plan), indent=2, default=str)}\n```\n"
        if exception:
            import traceback
            msg += f"\n**Traceback:**\n```\n{traceback.format_exc()}\n```"
        return msg

    def _format_sql_error(self, qspec: QuerySpec, exception: SpecRejected) -> str:
        """Return a detailed error message for SQL Compiler rejection."""
        msg = "❌ SQL Compiler rejected QuerySpec\n\n"
        msg += f"**Reason:** {exception}\n\n"
        msg += "**Generated QuerySpec:**\n"
        msg += f"```\n{json.dumps(self._qspec_to_dict(qspec), indent=2, default=str)}\n```\n"
        return msg

    def _format_db_error(self, sql: str, params: Dict, exception: Exception) -> str:
        """Return a detailed error message for Database execution failure."""
        msg = "❌ Database execution failed\n\n"
        msg += f"**SQL:**\n```sql\n{sql}\n```\n\n"
        msg += f"**Parameters:**\n```\n{json.dumps(params, indent=2, default=str)}\n```\n\n"
        msg += f"**Exception:** `{type(exception).__name__}: {exception}`\n"
        return msg

    # -----------------------------------------------------------------------
    # Helpers to convert objects to dict for debug logging
    # -----------------------------------------------------------------------
    def _plan_to_dict(self, plan: SemanticPlan) -> Dict[str, Any]:
        """Convert SemanticPlan to a serializable dict for debug logging."""
        return {
            "raw_query": plan.raw_query,
            "normalized_query": plan.normalized_query,
            "operation": plan.operation.value,
            "primary_entity": plan.primary_entity.entity_name if plan.primary_entity else None,
            "related_entities": [e.entity_name for e in plan.related_entities],
            "filters": [
                {
                    "attribute": f.attribute,
                    "operator": f.operator,
                    "value": f.value,
                    "logical_connector": f.logical_connector
                }
                for f in plan.filters
            ],
            "sort_by": plan.sort_by,
            "sort_order": plan.sort_order.value if plan.sort_order else None,
            "limit": plan.limit,
            "offset": plan.offset,
            "selected_tables": plan.selected_tables,
            "join_paths": plan.join_paths,
            "attribute_ownership": plan.attribute_ownership,
            "confidence_score": {
                "entity": plan.confidence_score.entity,
                "identifier": plan.confidence_score.identifier,
                "attributes": plan.confidence_score.attributes,
                "operation": plan.confidence_score.operation,
                "filters": plan.confidence_score.filters,
                "relationships": plan.confidence_score.relationships,
                "weighted_score": plan.confidence_score.weighted_score,
            },
            "requires_clarification": plan.requires_clarification,
            "clarification_prompt": plan.clarification_prompt,
        }

    def _qspec_to_dict(self, qspec: QuerySpec) -> Dict[str, Any]:
        """Convert QuerySpec to a serializable dict for debug logging."""
        return {
            "table": qspec.table,
            "columns": qspec.columns,
            "filters": [{"col": f.col, "op": f.op, "val": f.val} for f in qspec.filters],
            "group_by": qspec.group_by,
            "order_by": qspec.order_by,
            "agg": qspec.agg,
            "agg_col": qspec.agg_col,
            "limit": qspec.limit,
            "joins": [{"table": j.table, "left_col": j.left_col, "right_col": j.right_col} for j in qspec.joins],
            "shape": qspec.shape,
            "needs_clarification": qspec.needs_clarification,
            "candidates": qspec.candidates,
            "report": qspec.report,
            "entity_noun": qspec.entity_noun,
        }


# ---------------------------------------------------------------------------
# Factory function for dependency injection
# ---------------------------------------------------------------------------
def get_orchestrator(
    semantic_planner: SemanticPlanner,
    execution_planner: ExecutionPlanner,
    schema_registry: SchemaRegistry,
    response_formatter: ResponseFormatter,
    intent_router=None,
    entity_resolver_fallback=None,
    logger=None,
    debug_mode: bool = False,
) -> QueryOrchestrator:
    """
    Create a QueryOrchestrator instance with the given dependencies.
    """
    return QueryOrchestrator(
        semantic_planner=semantic_planner,
        execution_planner=execution_planner,
        schema_registry=schema_registry,
        response_formatter=response_formatter,
        intent_router=intent_router,
        entity_resolver_fallback=entity_resolver_fallback,
        logger=logger,
        debug_mode=debug_mode,
    )