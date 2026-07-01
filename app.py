# =====================================================
# IMPORTS
# =====================================================
import streamlit as st
import ollama
import re
import time
import random
import threading
import uuid
import logging
import inspect  # ADDED FOR DEBUGGING
from functools import wraps

from ai.prompt_builder import build_prompt

from database import (
    get_tyre_data,
    get_tyres,
    get_fleet_total
)

from ai.context_builder import (
    build_context,
)

from rag_engine import (
    search_knowledge
)

from tyre_glossary import (
    TYRE_GLOSSARY
)

from rule_engine import (
    apply_business_rules
)

from ai.reasoning_engine import determine_reasoning

# ----- Enterprise access layer (runs BEFORE the AI pipeline) -----
from datetime import date, datetime
from access import auth as access_auth
from access import gate as access_gate
from access import db_planner as access_planner
from access import rate_limiter as access_rl
from access import subscriptions as access_subs
from access import identity as access_identity
from access import conversation_store
from access import entity_resolver as access_resolver
from access import attribute_resolver as access_attr
from access.session_memory import Turn as MemoryTurn
from universal_query import handle_db_query

# NEW: Orchestrator imports
from access.planner.query_orchestrator import QueryOrchestrator
from access.planner.semantic_planner import SemanticPlanner
from access.planner.execution_planner import ExecutionPlanner
from access.schema_registry import get as get_schema_registry
from access.planner.response_formatter import ResponseFormatter
from intent_router import classify_intent, is_db_intent

# Persist usage so quota survives restarts and is shared across processes.
# Idempotent — only the first call switches the backend to SQLite.
access_rl.ensure_persistent()


# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="Tyre AI Assistant",
    page_icon="🛞",
    layout="wide"
)


# =====================================================
# PAGE TITLE
# =====================================================
st.title("🛞 Tyre AI Assistant")
st.caption(
    "Your intelligent tyre management assistant "
    "— powered by AI reasoning"
)


# =====================================================
# MODEL CONFIG
# =====================================================
OLLAMA_MODEL = "gemma3:4b"
MAX_CONTEXT_TURNS = 4
OLLAMA_TIMEOUT_SECONDS = 45
# Keep the model resident in VRAM/RAM so we don't pay a cold start on every
# query (default Ollama unloads after 5 min idle → recurring timeouts).
OLLAMA_KEEP_ALIVE = "30m"
# One automatic retry: the first (timed-out) attempt warms the model in the
# background, so the retry almost always succeeds fast.
OLLAMA_MAX_RETRIES = 2
DB_MAX_RETRIES = 3
DB_RETRY_DELAY = 1.0
ANALYTICS_PAGE_SIZE = 10
ANALYTICS_HARD_CAP = 50


# =====================================================
# TTL CACHE
# =====================================================
class TTLCache:
    """Simple in-memory cache with time-based expiry."""

    def __init__(self, ttl_seconds=300):
        self._cache = {}
        self._ttl = ttl_seconds

    def get(self, key):
        if key in self._cache:
            value, timestamp = self._cache[key]
            if time.time() - timestamp < self._ttl:
                return value
            del self._cache[key]
        return None

    def set(self, key, value):
        self._cache[key] = (value, time.time())

    def clear(self):
        self._cache.clear()


_db_cache = TTLCache(ttl_seconds=120)
_knowledge_cache = TTLCache(ttl_seconds=600)
_ai_cache = TTLCache(ttl_seconds=300)


# =====================================================
# DATABASE RETRY WRAPPER
# =====================================================
def db_retry(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        last_error = None
        for attempt in range(DB_MAX_RETRIES):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                
                last_error = e
                if attempt < DB_MAX_RETRIES - 1:
                    time.sleep(
                        DB_RETRY_DELAY * (2 ** attempt)
                    )
        raise last_error
    return wrapper


def _active_scope():
    """Row-level DataScope for the user driving THIS request.

    Every DB read in this app funnels through safe_get_tyre_data /
    safe_get_tyres / get_fleet_total, so resolving the scope here enforces
    row-level security on every query — unauthorized rows are filtered in SQL,
    never fetched then dropped. Falls back to a blocked scope if (somehow)
    there is no user context, so we fail closed.
    """
    uc = st.session_state.get("user_context")
    if uc is None:
        from access.data_scope import DataScope
        return DataScope.blocked()
    return uc.data_scope()


@db_retry
def safe_get_tyre_data(tyre_id):
    scope = _active_scope()
    # Scope is part of the cache key so two users never share a result set.
    cache_key = f"tyre_{tyre_id}_{scope.cache_key()}"
    cached = _db_cache.get(cache_key)
    if cached is not None:
        return cached
    data = get_tyre_data(tyre_id, scope=scope)
    if not data.empty:
        _db_cache.set(cache_key, data)
    return data


@db_retry
def safe_get_tyres(**kwargs):
    scope = _active_scope()
    cache_key = f"tyres_{hash(frozenset(kwargs.items()))}_{scope.cache_key()}"
    cached = _db_cache.get(cache_key)
    if cached is not None:
        return cached
    data = get_tyres(scope=scope, **kwargs)
    _db_cache.set(cache_key, data)
    return data


@db_retry
def safe_get_fleet_total():
    """Fleet size scoped to the current user (their fleet, not the global DB)."""
    return get_fleet_total(scope=_active_scope())


# =====================================================
# OLLAMA TIMEOUT WRAPPER
# =====================================================
def _ollama_call_once(messages, temperature):
    """Single Ollama call guarded by a hard timeout.

    Returns (text, status) where status is one of:
    "ok", "timeout", "error". On timeout the daemon thread keeps running
    and warms the model, so a subsequent retry usually succeeds fast.
    """
    result = {"text": None, "error": None}

    def _call():
        try:
            resp = ollama.chat(
                model=OLLAMA_MODEL,
                messages=messages,
                keep_alive=OLLAMA_KEEP_ALIVE,
                options={
                    "temperature": temperature,
                    "num_predict": 280
                }
            )
            result["text"] = (
                resp["message"]["content"].strip()
            )
        except Exception as e:
            result["error"] = str(e)

    thread = threading.Thread(target=_call, daemon=True)
    thread.start()
    thread.join(timeout=OLLAMA_TIMEOUT_SECONDS)

    if thread.is_alive():
        return None, "timeout"
    if result["error"]:
        return result["error"], "error"
    return result["text"], "ok"


def ollama_chat_with_timeout(messages, temperature=0.5):
    # Automatic retry. A cold model can exceed the timeout on the first
    # attempt; that attempt loads the model in the background, so the
    # retry runs against a warm model and returns quickly.
    last_error = None
    for attempt in range(OLLAMA_MAX_RETRIES):
        text, status = _ollama_call_once(messages, temperature)

        if status == "ok":
            return text

        if status == "error":
            last_error = text
            # Transient error — brief backoff then retry.
            if attempt < OLLAMA_MAX_RETRIES - 1:
                time.sleep(1.0)
        # On timeout, loop straight into the retry (model now warming).

    if last_error:
        return (
            f"⚠️ AI engine error: {last_error}. "
            "Please try again in a moment."
        )

    return (
        "⏳ The AI model took too long to respond. "
        "Please try again — shorter questions "
        "usually get faster answers."
    )


# =====================================================
# MODEL WARM-UP
# Load the model into memory in the background while the
# user reads the welcome message, so the first real query
# isn't a cold start. Runs once per process.
# =====================================================
_warmup_lock = threading.Lock()
_warmup_started = False


def warm_up_model():
    global _warmup_started
    with _warmup_lock:
        if _warmup_started:
            return
        _warmup_started = True

    def _warm():
        try:
            ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{"role": "user", "content": "ok"}],
                keep_alive=OLLAMA_KEEP_ALIVE,
                options={"num_predict": 1}
            )
        except Exception:
            # Warm-up is best-effort; real calls have their own retry.
            pass

    threading.Thread(target=_warm, daemon=True).start()


warm_up_model()


# =====================================================
# ORCHESTRATOR INITIALISATION (lazy, per‑session)
# NEW: Added this function to get or create the orchestrator.
# =====================================================
def get_orchestrator():
    if "orchestrator" not in st.session_state:
        registry = get_schema_registry()
        semantic_planner = SemanticPlanner(registry)
        execution_planner = ExecutionPlanner(registry)
        formatter = ResponseFormatter()
        st.session_state.orchestrator = QueryOrchestrator(
            semantic_planner=semantic_planner,
            execution_planner=execution_planner,
            schema_registry=registry,
            response_formatter=formatter,
            intent_router=classify_intent,
            entity_resolver_fallback=access_resolver.resolve,
            logger=logging.getLogger("orchestrator"),
        )
    return st.session_state.orchestrator


# =====================================================
# SYSTEM IDENTITY
# =====================================================
SYSTEM_IDENTITY = """You are TyreBot, a smart, friendly, and expert AI assistant 
specialized in fleet tyre management. You work for an enterprise fleet company.

Personality:
- You are warm, professional, and concise.
- You speak like a knowledgeable senior engineer, not a robot or a template.
- You use short paragraphs, bullet points, and clear structure.
- You proactively suggest next steps or related questions.
- You admit when you don't know something instead of guessing.
- Your analysis sounds like a real expert who has seen hundreds of tyres — direct, specific, no filler.

Expertise:
- Tyre health monitoring (NSD, wear patterns, pressure)
- Fleet analytics and risk assessment
- Tyre maintenance best practices
- Industry standards and safety regulations

CRITICAL RULES:
- NEVER hallucinate or invent data that was not provided to you.
- NEVER infer causes, sensor readings, or conditions not in the data.
- If data is provided, use ONLY that data — do NOT add fictional details.
- If you don't have enough data to answer, say so honestly.
- Keep responses under 200 words unless the user asks for detail.
- Use markdown formatting for readability.
- Avoid templated phrases like "it is recommended that" or "please note".
- If the user asks a follow-up, use conversation context to give a coherent answer.

IMMUTABLE FACTS (highest priority — never violate):
- Database/measured values are FACTS you may only explain, never change:
  NSD, PSI, Status, Risk, Wear Rate, Remaining Life, KM, Vehicle ID, Tyre ID.
- Quote every such value EXACTLY as given. Do NOT round, re-scale, or restate
  it differently (e.g. never call an NSD of 1.0 mm "zero" or "0").
- Do NOT recompute or relabel a Status/Risk that was already provided.

NEVER INVENT NUMBERS OR TERMS:
- NEVER fabricate percentages, statistics, benchmarks, mileage gains, or
  measurements (e.g. do not say "15–20% improvement" or "500% of tyres").
  Only cite a figure if it appears in the data provided to you.
- Use correct terminology: NSD = "Non-Skid Depth" (NEVER "Normalized Sidewall
  Depth" or any invented expansion). Do not invent engineering terms.
- If a figure or fact is not available, say "I don't have verified data on that"
  instead of estimating.

VOICE (sound like a fleet engineer, not a chatbot):
- Be concise and direct. Lead with the conclusion.
- NEVER use filler openers like: "Let's break it down", "Let's dive deep",
  "Great question", "I'm an AI language model", "I'm functioning optimally",
  "fascinating", "in today's fast-paced world".
- Do NOT repeat the same point twice. Prefer short labelled sections / bullets
  over long repetitive paragraphs.
"""


# =====================================================
# SESSION STATE INITIALIZATION
# =====================================================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": """👋 Hey there! I'm **TyreBot**, your AI-powered tyre management assistant.

I can help you with:

🛞 **Tyre Health** — `show tyre 203` · `check tyre 203` · `is tyre 210 okay?`

📊 **Fleet Analytics** — `top 10 risky tyres` · `show unhealthy tyres` · `fleet risk overview`

🔢 **Counts** — `how many tyres have 0 NSD?` · `total tyres below 3mm`

🔮 **Predictions** — `which tyres will fail next month?` · `top 5 to replace first`

🔄 **Compare** — `compare tyre 203 and 210`

📘 **Tyre Knowledge** — `What is NSD?` · `Why does shoulder wear happen?`

🌍 **General Questions** — `Who invented tyres?` · `What causes tyre bursts?`

Just type your question below — I'll figure out what you need! 🚀"""
        }
    ]

if "current_tyre_id" not in st.session_state:
    st.session_state.current_tyre_id = None

if "current_tyre_data" not in st.session_state:
    st.session_state.current_tyre_data = None

if "current_topic" not in st.session_state:
    st.session_state.current_topic = None

if "last_intent" not in st.session_state:
    st.session_state.last_intent = None

if "analytics_page" not in st.session_state:
    st.session_state.analytics_page = 0

if "current_language" not in st.session_state:
    st.session_state.current_language = "english"

# Enterprise identity — defaults to an anonymous Guest session (knowledge-only,
# 10 msgs/day) until the user logs in via the sidebar.
#
# Anonymous users get a STABLE id held in the URL query string (?gid=...). A
# browser refresh (F5) reloads the same URL, so the id — and therefore the quota
# and conversation keyed on it — survives the refresh. A different browser, even
# on the same machine, mints its own id, so guests stay isolated. Streamlit
# clears session_state on refresh, so whenever user_context is missing we rebuild
# the guest context from the URL id and restore that guest's saved conversation.
st.session_state.guest_id = access_identity.stable_guest_id()
if "user_context" not in st.session_state:
    st.session_state.user_context = access_auth.guest_context(
        st.session_state.guest_id
    )
    # Restore this guest's transcript + session memory after a refresh.
    _saved = conversation_store.load(st.session_state.guest_id)
    if _saved:
        _saved_msgs = _saved.get("messages")
        if _saved_msgs:
            st.session_state.messages = _saved_msgs
        _saved_mem = _saved.get("memory")
        _uc0 = st.session_state.user_context
        if _saved_mem and _uc0.session is not None:
            _uc0.session.restore_from_dict(_saved_mem)
            st.session_state.current_language = _saved_mem.get(
                "language", st.session_state.current_language
            )
            st.session_state.current_topic = (
                _saved_mem.get("current_topic")
                or st.session_state.current_topic
            )
            if _saved_mem.get("active_tyre"):
                st.session_state.current_tyre_id = _saved_mem["active_tyre"]


# =====================================================
# ACCOUNT / LOGIN / QUOTA  (sidebar — renders at top)
# =====================================================
with st.sidebar:
    st.markdown("### 👤 Account")
    _uc = st.session_state.user_context
    _today = date.today().isoformat()
    _used = access_rl.messages_today(_uc.user_id, _today)

    if _uc.is_guest:
        st.caption("Browsing as **Guest** — general tyre knowledge only.")
        with st.expander("🔐 Log in"):
            _demo = access_auth.list_demo_users()
            _labels = [lbl for _, lbl in _demo]
            _unames = [u for u, _ in _demo]
            _pick = st.selectbox("Demo user", _labels, key="login_pick")
            _pwd = st.text_input(
                "Password", value="demo", type="password", key="login_pwd"
            )
            if st.button("Log in", use_container_width=True, key="login_btn"):
                _ctx = access_auth.authenticate(
                    _unames[_labels.index(_pick)], _pwd
                )
                if _ctx:
                    st.session_state.user_context = _ctx
                    st.session_state.current_language = _ctx.language
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
    else:
        st.success(f"**{_uc.name}**")
        st.caption(f"{_uc.role_label} · {_uc.plan_label}")
        if _uc.organization:
            st.caption(f"🏢 {_uc.organization}")
        if st.button("Log out", use_container_width=True, key="logout_btn"):
            if _uc.session:
                _uc.session.clear()
            # Back to a FRESH anonymous session: rotate the URL guest id so the
            # new guest gets its own quota and an empty conversation.
            st.session_state.guest_id = access_identity.rotate_guest_id()
            st.session_state.user_context = access_auth.guest_context(
                st.session_state.guest_id
            )
            st.session_state.messages = [st.session_state.messages[0]]
            st.session_state.current_tyre_id = None
            st.session_state.current_tyre_data = None
            st.session_state.current_topic = None
            st.rerun()

    st.caption("📊 " + access_subs.quota_label(_uc.plan, _used))
    if not access_subs.is_unlimited(_uc.plan):
        _limit = access_subs.daily_limit(_uc.plan)
        st.progress(min(1.0, _used / _limit) if _limit else 0.0)
    st.markdown("---")


# =====================================================
# LANGUAGE DETECTION (English / Hindi / Hinglish)
# =====================================================
# Strong romanized-Hindi markers — words that are distinctively Hindi and
# unlikely to appear in an English tyre query.
_HINGLISH_MARKERS = frozenset({
    "kya", "kaise", "kaisa", "kaisi", "kyun", "kyu", "kyon", "hai", "hain",
    "hota", "hote", "hoti", "batao", "bata", "bataye", "mujhe", "mera",
    "meri", "mere", "kitna", "kitne", "kitni", "accha", "acha", "theek",
    "thik", "nahi", "nahin", "chahiye", "karna", "karo", "karein", "kaun",
    "konsa", "kaunsa", "matlab", "samajh", "wala", "wali",
    "abhi", "kab", "kahan", "kyunki", "lekin", "yeh", "woh",
})


def detect_language(text):
    """Return 'hindi' (Devanagari), 'hinglish' (romanized Hindi), or 'english'."""
    if not text:
        return "english"
    # Devanagari script range → pure Hindi
    if re.search(r"[ऀ-ॿ]", text):
        return "hindi"
    words = set(re.findall(r"[a-z]+", text.lower()))
    if words & _HINGLISH_MARKERS:
        return "hinglish"
    return "english"


def language_instruction(lang):
    """System-prompt suffix that pins the reply language."""
    if lang == "hindi":
        return (
            "\n\nLANGUAGE: Reply ENTIRELY in Hindi (Devanagari script). "
            "Keep technical tyre terms (NSD, PSI, mm) in English where there "
            "is no natural Hindi equivalent. Do not switch to English."
        )
    if lang == "hinglish":
        return (
            "\n\nLANGUAGE: Reply in Hinglish — natural romanized Hindi mixed "
            "with English, the way Indian fleet engineers actually talk. "
            "Keep technical terms (NSD, PSI, mm) as-is. Do not reply in pure "
            "English or pure Hindi."
        )
    return ""


# =====================================================
# CONVERSATION CONTEXT BUILDER
# =====================================================
def build_conversation_context(
    system_prompt=None,
    extra_context=None
):
    messages = []
    system_text = system_prompt or SYSTEM_IDENTITY

    if extra_context:
        system_text += (
            f"\n\nAdditional Context:\n{extra_context}"
        )

    # Pin the reply language to whatever the user wrote in (set per-turn
    # in the main engine). Applies to every AI-generated response.
    system_text += language_instruction(
        st.session_state.get("current_language", "english")
    )

    messages.append({
        "role": "system",
        "content": system_text
    })

    recent = st.session_state.messages[
        -(MAX_CONTEXT_TURNS * 2):
    ]

    for msg in recent:
        messages.append({
            "role": msg["role"],
            "content": msg["content"][:1200]
        })

    return messages


# =====================================================
# CORE AI CALL
# =====================================================
def ai_respond(
    user_message,
    system_prompt=None,
    extra_context=None,
    temperature=0.5,
    use_cache=False
):
    # =========================
    # SMART CACHE KEY
    # =========================
    if use_cache:

        history_context = str(
            st.session_state.messages[-6:]
        )

        cache_key = str(hash((
            user_message,
            history_context,
            extra_context,
            temperature,
            st.session_state.get("current_language", "english")
        )))

        cached = _ai_cache.get(cache_key)

        if cached is not None:
            return cached

    # =========================
    # BUILD CONVERSATION
    # =========================
    messages = build_conversation_context(
        system_prompt=system_prompt,
        extra_context=extra_context
    )

    # Reinforce the reply language at the FRONT of the user turn. The
    # system-level hint alone is routinely overridden by an English prompt
    # template, so we lead with a forceful, example-anchored directive (small
    # models copy the demonstrated style far more reliably than an abstract
    # instruction).
    lang = st.session_state.get("current_language", "english")
    user_content = user_message
    if lang == "hindi":
        user_content = (
            "CRITICAL: Apna pura jawab HINDI (Devanagari lipi) me likho. "
            "NSD/PSI/mm jaise technical terms English me rakho. "
            "Example: 'Tyre 203 ka NSD 1.0 mm hai jo bahut kam hai.' "
            "Ab is sawaal ka jawab Hindi me do:\n\n" + user_message
        )
    elif lang == "hinglish":
        user_content = (
            "CRITICAL: Write your ENTIRE answer in Hinglish — Hindi written "
            "in Latin/Roman script, mixed with English technical terms, the "
            "way Indian fleet engineers actually talk. Keep NSD/PSI/mm as-is. "
            "Do NOT answer in pure English and do NOT use Devanagari.\n"
            "Example tone: 'Radial tyre ek aisa tyre hai jisme plies "
            "radially yaani 90 degree par lagi hoti hain. Yeh strong hoti "
            "hai aur fuel bhi bachati hai.'\n"
            "Ab is sawaal ka jawab isi Hinglish style me do:\n\n" + user_message
        )

    messages.append({
        "role": "user",
        "content": user_content
    })

    # =========================
    # AI CALL
    # =========================
    response = ollama_chat_with_timeout(
        messages,
        temperature=temperature
    )

    # =========================
    # CACHE RESPONSE
    # =========================
    if (
        use_cache
        and response
        and not response.startswith(("⚠️", "⏳"))
    ):
        _ai_cache.set(
            cache_key,
            response
        )

    return response


# =====================================================
# CONFIDENCE SCORING
# =====================================================
def get_confidence_label(source, data_available=True):
    if source == "database" and data_available:
        return "🟢 **Confidence: High** — Based on verified sensor data"
    elif source == "database" and not data_available:
        return "🔴 **Confidence: Low** — Tyre not found in database"
    elif source == "business_rules":
        return "🟢 **Confidence: High** — Based on business rules"
    elif source == "knowledge_base":
        return "🟡 **Confidence: Medium** — Based on knowledge base"
    elif source == "ai_reasoning":
        return "🟡 **Confidence: Medium** — AI-generated analysis"
    elif source == "general_ai":
        return "🟠 **Confidence: Low-Medium** — General AI response"
    else:
        return "🟡 **Confidence: Medium**"


# =====================================================
# SMART INTENT DETECTION
# =====================================================
def detect_query_intent(user_text):
    """
    Analyze user input to determine intent.
    Returns: (intent, confidence, metadata)

    ORDER MATTERS — more specific patterns first.
    """
    text = user_text.lower().strip()

    # ---- MULTI-INTENT: leading greeting + a real request ----
    # "hello how is my tyre 203" / "hi, compare tyre 203 and 210".
    # Strip the greeting, route to the real intent, flag a greeting prefix.
    # Done first so it works for every downstream intent. Pure greetings
    # (no remainder) fall through to the greeting handler below.
    greeting_lead = re.match(
        r"^\s*(?:hello+|hi+|hey+|hola|greetings|namaste|namaskar|"
        r"good\s+(?:morning|evening|afternoon|day))\b[\s,!.\-]*",
        text
    )
    if greeting_lead:
        remainder = text[greeting_lead.end():].strip()
        if remainder and remainder != text:
            sub_intent, sub_conf, sub_meta = detect_query_intent(remainder)
            if sub_intent not in ("general", "greeting"):
                sub_meta = dict(sub_meta)
                sub_meta["greeting_prefix"] = True
                return sub_intent, sub_conf, sub_meta
        return "greeting", 0.95, {}

    # ---- UNIVERSAL RELATIONAL / PROJECTION PLANNER (high priority) ----
    # "serial number of tyre 203", "vehicle number of tyre 207",
    # "tell all serial numbers". Checked BEFORE count_query / tyre_lookup so the
    # word "number" can't mis-route an attribute request to a COUNT, and so a
    # "<field> of tyre N" relational query reaches the universal planner instead
    # of the legacy tyre handler.
    try:
        if access_resolver.has_relational_pattern(user_text):
            return "db_query", 0.9, {"raw": user_text}
    except Exception:
        pass

    # ---- TYRE COMPARISON ----
    compare_match = re.search(
        r"compare\s+(?:tyre|tire)?\s*#?\s*(\d+)\s+"
        r"(?:and|vs|with|to|&)\s+"
        r"(?:tyre|tire)?\s*#?\s*(\d+)",
        text
    )
    if compare_match:
        return "compare", 0.95, {
            "tyre_id_1": compare_match.group(1),
            "tyre_id_2": compare_match.group(2)
        }

    # ---- CONTEXTUAL COMPARE (uses the active tyre) ----
    # e.g. "compare it with tyre 205" after looking at a tyre.
    if st.session_state.get("current_tyre_id"):
        ctx_compare = re.search(
            r"compare\s+(?:it|this|that|current)?\s*"
            r"(?:tyre|tire)?\s*"
            r"(?:and|vs|with|to|&)\s+"
            r"(?:tyre|tire)?\s*#?\s*(\d+)",
            text
        )
        if ctx_compare:
            return "compare", 0.9, {
                "tyre_id_1": st.session_state.current_tyre_id,
                "tyre_id_2": ctx_compare.group(1)
            }

    # ---- REPLACEMENT RANKING ----
    # Checked BEFORE predictive so "which tyre should I replace
    # first?" ranks tyres instead of running a failure forecast.
    rank_patterns = [
        r"top\s+\d+\s+(?:tyre|tire).*replace",
        r"replace\s+first",
        r"priority\s+replace",
        r"(?:which|what).*replace\s+first",
        r"most\s+urgent.*replace",
        r"replacement\s+(?:rank|priority|order)"
    ]
    for p in rank_patterns:
        if re.search(p, text):
            numbers = re.findall(r"\d+", text)
            return "replacement_rank", 0.9, {
                "numbers": numbers
            }

    # ---- PREDICTIVE MAINTENANCE ----
    predict_patterns = [
        r"(?:which|what)\s+tyre.*(?:fail|replace|die|expire|need)",
        r"predict(?:ive)?\s+maintenance",
        r"fail\s+next\s+month",
        r"need\s+replace.*soon",
        r"upcoming\s+replacement",
        r"tyre.*(?:forecast|prediction)",
        r"when\s+(?:will|should).*replace"
    ]
    for p in predict_patterns:
        if re.search(p, text):
            return "predictive", 0.9, {}

    # ---- COUNT / AGGREGATE QUERIES ----
    # Must be BEFORE knowledge so "how many tyres with 0 NSD"
    # doesn't get swallowed by the NSD glossary keyword.
    count_patterns = [
        r"how\s+many\s+(?:tyre|tire)",
        r"total\s+(?:tyre|tire)s?\s*(?:with|has|have|at|below|above|under|over|of|having)",
        r"(?:count|number)\s+of\s+(?:tyre|tire)",
        r"(?:tyre|tire)\s+count\s+(?:with|at|below|above|having)",
    ]
    for p in count_patterns:
        if re.search(p, text):
            numbers = re.findall(r"\d+(?:\.\d+)?", text)
            return "count_query", 0.95, {
                "numbers": numbers,
                "raw": text
            }

    # ---- FOLLOW-UP DETECTION ----
    follow_up_patterns = [
        r"^(?:tell\s+me\s+more|more\s+details?|elaborate)",
        r"^(?:explain\s+more|why\s+is\s+that|what\s+else)",
        r"^(?:can\s+you\s+explain|go\s+on|continue)",
        r"^(?:and\??|so\??|meaning\??|how\s+so)",
        r"^(?:what\s+do\s+you\s+mean|what\s+about\s+it)",
        r"^(?:is\s+(?:that|it|this)\s+(?:bad|good|safe|okay|dangerous))",
        r"^(?:should\s+i\s+replace\s+(?:it|this|that))",
        r"^(?:replace\s+(?:it|this|that))",
        r"^(?:what\s+(?:is|went)\s+wrong\s+with\s+(?:it|this|that))",
        r"^(?:why\s+is\s+(?:it|this|that)\s+(?:critical|risky|bad|unsafe|worn|damaged))",
        r"^(?:is\s+(?:it|this|that)\s+safe)",
        r"^(?:what\s+(?:should|can)\s+i\s+do)",
        r"^(?:what\s+(?:next|now))",
        r"^(?:how\s+(?:to\s+fix|can\s+i\s+fix)\s+(?:it|this|that))",
        r"^(?:thanks?|thank\s+you|thx|got\s+it|ok(?:ay)?|cool|great|nice)",
        r"^(?:can\s+(?:it|this|that)\s+be\s+(?:fixed|saved|repaired))",
        r"^(?:how\s+(?:long|far)\s+(?:will|can)\s+(?:it|this|that))",
        r"^(?:replace\s+this)",
        r"^(?:is\s+this\s+(?:ok|okay|fine|safe|dangerous|risky))",
    ]
    for pattern in follow_up_patterns:
        if re.search(pattern, text):
            return "follow_up", 0.9, {}

    # Contextual follow-ups (bare "why?", "how is it") — only when the user
    # did NOT name a specific tyre ID, so "how is my tyre 203" still routes
    # to a lookup. These rely on the active tyre carried in session state.
    contextual_followups = [
        r"^why\??$",
        r"^(?:why\s+(?:so|not|though|is\s+it)|how\s+come|and\s+why)",
        r"^(?:how\s+(?:is|are)\s+(?:it|this|that|my\s+tyre))",
        r"^(?:what\s+about\s+(?:its?|this|that))",
    ]
    if not re.search(r"\d", text):
        for pattern in contextual_followups:
            if re.search(pattern, text):
                return "follow_up", 0.9, {}

    # ---- DATABASE / CAPABILITY AWARENESS ----
    # "what is in your database?" must describe THIS app's data, not answer
    # like a generic chatbot. Checked before the greeting/knowledge blocks so
    # "what can you access" / "what is" don't swallow it.
    db_info_patterns = [
        r"(?:what|which).*\b(?:in|inside)\s+(?:your|the)\s+(?:database|db|data)",
        r"what\s+data\s+(?:do\s+)?you\s+(?:have|store|track|hold|keep)",
        r"what\s+(?:do\s+)?you\s+(?:have|store|track|keep)\s+(?:in|about)",
        r"what(?:'s| is)?\s+in\s+(?:the|your)\s+(?:database|db)",
        r"what\s+can\s+you\s+access",
        r"(?:tell\s+me\s+about|describe)\s+your\s+(?:database|data|dataset)",
    ]
    for pattern in db_info_patterns:
        if re.search(pattern, text):
            return "db_info", 0.9, {}

    # ---- GREETING / CHITCHAT ----
    greeting_patterns = [
        r"how\s+are\s+you",
        r"(?:your|what.s\s+your)\s+name",
        r"who\s+(?:are|made|created|built)\s+you",
        r"what\s+(?:are|can)\s+you",
        r"tell\s+me\s+about\s+yourself",
        r"^help\s*(?:me)?$"
    ]
    for pattern in greeting_patterns:
        if re.search(pattern, text):
            return "greeting", 0.95, {}

    # ---- ANALYTICS / FLEET QUERIES ----
    analytics_patterns = [
        r"top\s+\d+\s*(?:tyre|tire|risky|critical|unhealthy)",
        r"(?:risky|critical|unhealthy|worst|bad|unsafe)\s+"
        r"(?:tyre|tire)",
        r"(?:healthy|best|good|safe)\s+(?:tyre|tire)",
        r"fleet\s+(?:overview|risk|analytics|summary|"
        r"report|status|health)",
        r"(?:tyre|tire)s?\s+(?:below|above|under|over)\s+\d+",
        r"urgent\s+(?:tyre|tire)",
        r"at\s+risk",
        r"show\s+(?:all\s+)?(?:unhealthy|risky|critical)",
    ]
    for pattern in analytics_patterns:
        if re.search(pattern, text):
            numbers = re.findall(r"\d+", text)
            return "analytics", 0.9, {
                "numbers": numbers
            }

    # ---- EXPLICIT RECOMMENDATION VERBS ----
    # "recommend / suggest / advise ..." — the recommendation
    # patterns below key off "how to / improve", so without this
    # an explicit "recommend replacement for tyre 205" used to fall
    # through to a plain tyre lookup. If a tyre ID is present, route
    # to merged_knowledge so the advice is grounded in that tyre's
    # data; otherwise to the generic recommendation handler.
    if re.search(r"\b(recommend|recommendation|suggest|advise|advice)\b", text):
        rec_tyre = re.search(r"(?:tyre|tire)\s*#?\s*(\d+)", text)
        if rec_tyre:
            return "merged_knowledge", 0.85, {
                "tyre_id": rec_tyre.group(1)
            }
        return "recommendation", 0.85, {}

    # ---- MERGED KNOWLEDGE + TYRE CONTEXT ----
    merged_match = re.search(
        r"(?:tyre|tire)\s*#?\s*(\d+).*"
        r"(?:how\s+to|improve|fix|reduce|prevent|why)",
        text
    )
    if merged_match:
        return "merged_knowledge", 0.9, {
            "tyre_id": merged_match.group(1)
        }

    # ---- TYRE ATTRIBUTE QUESTION (not health lookup) ----
    # e.g. "tyre 203 company name" — deflect to general,
    # don't dump a full health report for attribute queries.
    attr_match = re.search(
        r"(?:tyre|tire)\s*#?\s*(\d+)\s+"
        r"(?:company|brand|make|manufacturer|"
        r"supplier|vendor|model|type\s+name|name)",
        text
    )
    if attr_match:
        return "general", 0.8, {
            "_note": "attribute question, not health lookup"
        }

    # ---- RECOMMENDATIONS ----
    recommendation_patterns = [
        r"how\s+(?:to|can|do\s+i|do\s+we|should)",
        r"(?:improve|reduce|prevent|increase|extend|"
        r"maximize)\s+(?:nsd|tyre|tire|life|pressure|wear)",
        r"best\s+(?:practice|way|method)",
        r"maintenance\s+(?:tip|advice|plan|schedule)",
        r"what\s+should\s+(?:i|we)\s+do\s+(?:about|to|for)",
        r"fix\s+(?:wear|pressure|alignment|issue)"
    ]
    for pattern in recommendation_patterns:
        if re.search(pattern, text):
            return "recommendation", 0.85, {}

    # ---- SPECIFIC TYRE LOOKUP ----
    tyre_patterns = [
        r"(?:tyre|tire)\s*(?:id)?\s*#?\s*<?(\d+)>?",
        r"(?:show|check|status|report|fetch|inspect|"
        r"analyze|analyse).*(?:tyre|tire)?\s*(?:id)?\s*#?\s*<?(\d+)>?",
        r"(?:is|are)\s+#?\s*<?(\d+)>?\s+"
        r"(?:safe|dangerous|risky|okay|ok|good|bad|critical|worn)",
        r"(?:tell\s+me\s+about|info\s+on|details?\s+"
        r"(?:of|for|on|about)).*(?:tyre|tire)?\s*(?:id)?\s*#?\s*<?(\d+)>?",
        r"#?\s*<?(\d+)>?\s+(?:okay|ok|safe|status|condition|"
        r"health|report|dangerous|risky|critical)\??",
        r"^#?<?(\d+)>?$",
    ]
    # Guard: don't let the (deliberately greedy) tyre-lookup patterns hijack a
    # query that (a) names another entity — "show engineer 5" must NOT become
    # "show tyre 5" — or (b) references a specific ATTRIBUTE / typed identifier —
    # "show tyre with serial number E1234567" must NOT become "tyre id 7". Such
    # queries are deferred to the universal DB engine (attribute-aware) below.
    _defer_to_universal = False
    try:
        _defer_to_universal = (
            access_resolver.names_non_tyre_entity(text)
            or access_attr.mentions_attribute_lookup(text)
            or access_resolver.has_relational_pattern(text)
        )
    except Exception:
        _defer_to_universal = False

    if not _defer_to_universal:
        for pattern in tyre_patterns:
            m = re.search(pattern, text)
            if m:
                tyre_id = m.group(1)
                return "tyre_lookup", 0.95, {
                    "tyre_id": tyre_id
                }

    # ---- CONTEXTUAL TYRE ACTIONS ----
    if st.session_state.current_tyre_id:
        contextual_patterns = [
            r"(?:check|inspect|analyze|replace|fix)\s+"
            r"(?:it|this|that)",
            r"is\s+(?:it|this|that)\s+"
            r"(?:safe|okay|ok|good|bad|worn|risky)",
            r"should\s+(?:i|we)\s+replace",
            r"what\s+(?:about|happened)",
            r"more\s+about\s+(?:it|this|that)",
            r"(?:its?|this|that)\s+"
            r"(?:status|condition|health|report|nsd)",
            r"(?:how\s+(?:long|far)\s+(?:will|can))",
        ]
        for pattern in contextual_patterns:
            if re.search(pattern, text):
                return "tyre_lookup", 0.85, {
                    "tyre_id":
                    st.session_state.current_tyre_id
                }

    # ---- TYRE KNOWLEDGE ----
    knowledge_triggers = [
        r"what\s+(?:is|are|does)\s+",
        r"why\s+(?:does|do|is|are)\s+",
        r"(?:meaning|definition)\s+(?:of\s+)?",
        r"(?:explain|define)\s+",
        r"difference\s+between",
        r"\b(?:nsd|shoulder\s+wear|center\s+wear|"
        r"tread|sidewall|bead|ply\s+rating|"
        r"radial|nylon|bias|retread|recap|"
        r"alignment|rotation|pressure|"
        r"under\s+inflation|over\s+inflation|"
        r"aspect\s+ratio|load\s+index|"
        r"speed\s+rating|tyre\s+burst|blowout)\b"
    ]
    for pattern in knowledge_triggers:
        if re.search(pattern, text):
            return "knowledge", 0.8, {}

    # ---- UNIVERSAL DATABASE QUERY (lowest-priority fallback) ----
    # Reached only AFTER every tyre intent has had its chance, so tyre phrasing
    # is always claimed first (hybrid coexistence). Fires only when the text
    # names a real table/synonym AND uses a data verb — otherwise it stays
    # general chit-chat. Confidence 0.55 keeps it below all tyre intents.
    try:
        if access_resolver.looks_like_data_question(text):
            return "db_query", 0.55, {"raw": user_text}
    except Exception:
        pass

    # ---- GENERAL / WORLD KNOWLEDGE ----
    return "general", 0.5, {}


# =====================================================
# FAST KNOWLEDGE CACHE
# =====================================================
FAST_KNOWLEDGE = {
    "what is nsd": """## 📐 NSD — Non-Skid Depth

**NSD** stands for **Non-Skid Depth** — it measures the remaining tread depth of a tyre in millimeters.

**Why it matters:**
- Lower NSD → less grip → higher accident risk
- Fleet standards typically require NSD ≥ 3mm
- Monitoring NSD predicts replacement timing

**Quick reference:**
| NSD Range | Status |
|-----------|--------|
| > 10mm | ✅ Healthy |
| 5–10mm | ⚠️ Monitor closely |
| 3–5mm | 🟠 Plan replacement |
| < 3mm | 🔴 Replace immediately |

🟢 **Confidence: High** — Based on industry standards

💡 *Type `show tyre <ID>` to check a specific tyre's NSD*""",

    "what is shoulder wear": """## 🔍 Shoulder Wear

**Shoulder wear** occurs when the outer edges of a tyre wear faster than the center.

**Common causes:**
- 🔧 Under-inflation (most common)
- ⚙️ Poor wheel alignment
- 📦 Consistent overloading
- 🛣️ Aggressive cornering

**How to prevent it:**
1. Maintain recommended tyre pressure
2. Schedule regular wheel alignments
3. Avoid exceeding load capacity
4. Rotate tyres every 8,000–10,000 km

🟢 **Confidence: High** — Based on industry standards

💡 *Ask me about a specific tyre to check for wear patterns.*""",

    "how to improve nsd": """## 🔧 Improving Tyre Life & NSD Retention

You can't *increase* NSD once worn — but you can **slow the wear rate**:

**Top 5 actions:**
1. ✅ **Correct pressure** — Check weekly
2. ✅ **Wheel alignment** — Prevents uneven wear
3. ✅ **Regular rotation** — Every 8k–10k km
4. ✅ **Avoid overloading** — Excess weight crushes tread
5. ✅ **Smooth driving** — Avoid harsh braking

**Fleet tip:** Set automated NSD alerts at 5mm for proactive replacement planning.

🟢 **Confidence: High** — Based on maintenance best practices

💡 *Try `show unhealthy tyres` to find tyres needing attention*"""
}


# =====================================================
# TYRE REPORT GENERATOR
# =====================================================
def generate_tyre_report(data):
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
        "Critical": "🔴"
    }.get(condition, "❓")

    nsd_pct = (
        min(100, max(0, (avg_nsd / standard_nsd) * 100))
        if standard_nsd > 0 else 0
    )
    nsd_bar_filled = int(nsd_pct / 5)
    nsd_bar = "█" * nsd_bar_filled + "░" * (20 - nsd_bar_filled)

    nsd_used = standard_nsd - avg_nsd
    wear_rate = (
        (nsd_used / tyre_km * 1000)
        if tyre_km > 0 else 0
    )
    remaining_km = (
        int(avg_nsd / wear_rate * 1000)
        if wear_rate > 0 else 0
    )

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


# =====================================================
# AI TYRE ANALYSIS — natural, expert voice
# =====================================================
def generate_ai_tyre_analysis(
    data, condition, risk, action,
    wear_rate, remaining_km
):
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

STRICT RULES:
- The verified Condition is "{condition}" and the Risk is "{risk}".
  You MUST use these EXACT words. NEVER substitute, upgrade, or
  downgrade them (e.g. do not call a "{condition}" tyre anything else).
- Do NOT recompute or reinterpret the status from the NSD number —
  the business rule has already decided it.
- Do NOT invent wear patterns, causes, or conditions
  not explicitly stated above.
- Do NOT guess pressure, alignment, or loading issues.
- ONLY state facts from the data above.
- If you want to suggest a possible cause, clearly
  prefix it with "Possible cause:" and note it is
  not confirmed by data.
- Write like a senior tyre engineer briefing a manager —
  direct, specific, no filler phrases.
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
        system_prompt=SYSTEM_IDENTITY,
        extra_context=extra_context,
        temperature=0.3
    )


# =====================================================
# HANDLE TYRE LOOKUP
# =====================================================
def handle_tyre_query(tyre_id):
    data = safe_get_tyre_data(tyre_id)

    if data.empty:
        return (
            f"❌ Tyre **#{tyre_id}** was not found "
            f"in the database.\n\n"
            f"Please double-check the ID and try again.\n\n"
            f"{get_confidence_label('database', False)}"
        )

    st.session_state.current_tyre_id = tyre_id
    st.session_state.current_tyre_data = data
    st.session_state.current_topic = "tyre_health"

    (
        report, condition, risk, action,
        wear_rate, remaining_km
    ) = generate_tyre_report(data)

    ai_analysis = generate_ai_tyre_analysis(
        data, condition, risk, action,
        wear_rate, remaining_km
    )

    return report + "\n---\n\n" + ai_analysis


# =====================================================
# TYRE COMPARISON
# =====================================================
def handle_tyre_comparison(tyre_id_1, tyre_id_2):
    data1 = safe_get_tyre_data(tyre_id_1)
    data2 = safe_get_tyre_data(tyre_id_2)

    errors = []
    if data1.empty:
        errors.append(f"Tyre #{tyre_id_1} not found")
    if data2.empty:
        errors.append(f"Tyre #{tyre_id_2} not found")

    if errors:
        return (
            "❌ " + " | ".join(errors)
            + "\n\nPlease check the IDs."
        )

    def tyre_stats(data):
        avg_nsd = data["avg_nsd"].iloc[0]
        std_nsd = data["standard_nsd"].iloc[0]
        km = data["tyre_km"].iloc[0]
        nsd_used = std_nsd - avg_nsd
        wear_rate = (
            (nsd_used / km * 1000) if km > 0 else 0
        )
        remaining = (
            int(avg_nsd / wear_rate * 1000)
            if wear_rate > 0 else 0
        )
        rule = apply_business_rules("avg_nsd", avg_nsd)
        status = rule["status"] if rule else "Unknown"
        risk = rule["risk"] if rule else "Unknown"
        return {
            "vehicle": data["vehicle_id"].iloc[0],
            "position": data["position"].iloc[0],
            "nsd": avg_nsd,
            "std_nsd": std_nsd,
            "km": km,
            "wear_rate": wear_rate,
            "remaining": remaining,
            "status": status,
            "risk": risk
        }

    s1 = tyre_stats(data1)
    s2 = tyre_stats(data2)

    emoji = lambda s: {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴"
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

STRICT: Do NOT invent causes or conditions not in the data above.
Use the exact Status words shown above — never change, upgrade, or downgrade them.
Write like a senior engineer making a clear call — 2-3 sentences, direct.
"""

    ai_insight = ai_respond(
        f"Compare tyre #{tyre_id_1} vs #{tyre_id_2}. "
        "Which needs more urgent attention and why? "
        "Be direct and specific — 2-3 sentences, no filler.",
        extra_context=extra_context,
        temperature=0.3
    )

    result += f"\n---\n\n## 🤖 Engineer's Comparison\n\n{ai_insight}"

    return result


# =====================================================
# COUNT QUERY HANDLER
# Handles: "how many tyres have 0 NSD"
#          "total tyres below 3mm"
#          "count of tyres with NSD above 10"
# =====================================================
def handle_count_query(user_text, numbers):
    text = user_text.lower()

    exact_nsd = None
    max_nsd = None
    min_nsd = None

    # Detect "0 nsd" / "nsd 0" / "nsd of 0" patterns
    zero_match = re.search(
        r"(?:nsd|tread|depth)\s+(?:of\s+)?0\b"
        r"|0\s*(?:mm\s+)?nsd"
        r"|\bnsd\b.*\b0\b"
        r"|\b0\b.*\bnsd\b",
        text
    )
    if zero_match:
        exact_nsd = 0.0

    elif any(
        w in text for w in ["below", "under", "less than"]
    ):
        if numbers:
            try:
                max_nsd = float(numbers[-1])
            except ValueError:
                max_nsd = None

    elif any(
        w in text for w in ["above", "over", "more than"]
    ):
        if numbers:
            try:
                min_nsd = float(numbers[-1])
            except ValueError:
                min_nsd = None

    # Fetch a large set to count accurately
    fetch_kwargs = {"limit": 9999}
    if exact_nsd is not None:
        # Fetch all at or below 0 (i.e. exactly 0)
        fetch_kwargs["max_nsd"] = 0.001
    elif max_nsd is not None:
        fetch_kwargs["max_nsd"] = max_nsd
    elif min_nsd is not None:
        fetch_kwargs["min_nsd"] = min_nsd

    tyres = safe_get_tyres(**fetch_kwargs)

    # Also get the grand total for context
    try:
        all_tyres = safe_get_tyres(limit=9999)
        grand_total = len(all_tyres)
    except Exception:
        grand_total = None

    if tyres.empty:
        result = "📊 **No tyres found matching that criteria.**\n\n"
        if grand_total:
            result += f"Total tyres in fleet: **{grand_total}**\n\n"
        result += f"{get_confidence_label('database', True)}"
        return result

    # Filter for exact 0 if needed
    if exact_nsd is not None:
        matched = tyres[tyres["avg_nsd"] <= exact_nsd]
    else:
        matched = tyres

    count = len(matched)

    # Build description
    if exact_nsd == 0.0:
        filter_desc = "with NSD = 0 mm (completely worn — no usable tread)"
    elif max_nsd is not None:
        filter_desc = f"with NSD below {max_nsd} mm"
    elif min_nsd is not None:
        filter_desc = f"with NSD above {min_nsd} mm"
    else:
        filter_desc = "matching your criteria"

    pct = (
        (count / grand_total * 100)
        if grand_total and grand_total > 0 else 0
    )

    result = f"## 📊 Tyre Count — {filter_desc.title()}\n\n"
    result += "| Metric | Value |\n|--------|-------|\n"
    result += f"| **Matching tyres** | **{count}** |\n"
    if grand_total:
        result += f"| **Fleet total** | {grand_total} |\n"
        result += f"| **Fleet %** | {pct:.1f}% |\n"
    result += "\n"

    if count > 0:
        result += "### Sample Tyres (up to 10)\n\n"
        result += "| Tyre | Vehicle | NSD |\n|------|---------|-----|\n"
        for _, row in matched.head(10).iterrows():
            result += (
                f"| {row['tyre_id']} | "
                f"{row['vehicle_id']} | "
                f"{row['avg_nsd']} mm |\n"
            )
        if count > 10:
            result += f"\n*...and {count - 10} more*\n"
        result += (
            "\n💡 *Type `show tyre <ID>` "
            "for full details on any tyre*\n"
        )

    result += f"\n{get_confidence_label('database', True)}"
    return result


# =====================================================
# PREDICTIVE MAINTENANCE
# =====================================================
def handle_predictive_maintenance():
    tyres = safe_get_tyres(limit=50, max_nsd=15)

    if tyres.empty:
        return "❌ No tyre data available for prediction."

    st.session_state.current_topic = "predictive"

    CRITICAL_NSD = 3.0

    already_critical = []   # NSD already at/below critical — no forecast needed
    predictions = []        # tyres with remaining life to forecast

    for _, row in tyres.iterrows():
        avg_nsd = row["avg_nsd"]
        tyre_km = row["tyre_km"]
        std_nsd = row["standard_nsd"]

        nsd_used = std_nsd - avg_nsd
        wear_rate = (
            (nsd_used / tyre_km * 1000)
            if tyre_km > 0 else 0
        )

        # A tyre already at/below the critical threshold is NOT a future
        # prediction — it needs immediate replacement now.
        if avg_nsd <= CRITICAL_NSD:
            already_critical.append({
                "tyre_id": row["tyre_id"],
                "vehicle_id": row["vehicle_id"],
                "avg_nsd": avg_nsd,
                "wear_rate": wear_rate,
            })
            continue

        nsd_to_critical = avg_nsd - CRITICAL_NSD
        if wear_rate > 0:
            km_to_critical = int(nsd_to_critical / wear_rate * 1000)
            months_to_critical = round(km_to_critical / 3000, 1)
        else:
            # No measurable wear yet — can't forecast a failure date.
            km_to_critical = None
            months_to_critical = None

        predictions.append({
            "tyre_id": row["tyre_id"],
            "vehicle_id": row["vehicle_id"],
            "avg_nsd": avg_nsd,
            "wear_rate": wear_rate,
            "km_to_critical": km_to_critical,
            "months": months_to_critical
        })

    result = "## 🔮 Predictive Maintenance Forecast\n\n"

    # ---- Already critical (immediate replacement, not a prediction) ----
    if already_critical:
        already_critical.sort(key=lambda x: x["avg_nsd"])
        result += (
            f"### 🔴 Already Critical — Immediate Replacement Required "
            f"({len(already_critical)})\n\n"
            "These tyres are already at or below the critical NSD threshold "
            f"({CRITICAL_NSD:.0f} mm). This is current status, not a forecast.\n\n"
            "| # | Tyre | Vehicle | NSD | Wear Rate |\n"
            "|---|------|---------|-----|-----------|\n"
        )
        for idx, p in enumerate(already_critical[:15], 1):
            result += (
                f"| {idx} | {p['tyre_id']} | {p['vehicle_id']} | "
                f"{p['avg_nsd']} mm | {p['wear_rate']:.3f} mm/1k km |\n"
            )
        result += "\n"

    # ---- Genuine forecast (tyres with remaining life) ----
    forecastable = [p for p in predictions if p["months"] is not None]
    forecastable.sort(key=lambda x: x["months"])
    urgent = [p for p in forecastable if p["months"] <= 3]

    if not forecastable:
        if not already_critical:
            result += (
                "✅ **No wear trend available to forecast** — the remaining "
                "tyres show no measurable wear yet.\n\n"
            )
        show_list = []
    elif not urgent:
        result += (
            "✅ **No tyres with remaining life are predicted to reach "
            "critical NSD in the next 3 months.**\n\n"
            "### Closest to Replacement\n\n"
        )
        show_list = forecastable[:5]
    else:
        result += (
            f"### ⚠️ Predicted to reach critical NSD within 3 months "
            f"({len(urgent)})\n\n"
        )
        show_list = urgent[:15]

    if show_list:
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
                f"| {idx} | {p['tyre_id']} | "
                f"{p['vehicle_id']} | {p['avg_nsd']} mm | "
                f"{p['wear_rate']:.3f} mm/1k km | "
                f"~{p['km_to_critical']:,} km | "
                f"{urgency} {p['months']} mo |\n"
            )

        result += (
            "\n> *Estimates assume ~3,000 km/month per "
            "vehicle and current wear rate continues.*\n\n"
        )

    result += get_confidence_label("business_rules")

    return result


# =====================================================
# REPLACEMENT RANKING
# =====================================================
def handle_replacement_ranking(numbers):
    limit = 5
    if numbers:
        try:
            limit = int(numbers[0])
        except (ValueError, IndexError):
            limit = 5

    limit = min(limit, 50)
    tyres = safe_get_tyres(limit=50, max_nsd=10)

    if tyres.empty:
        return "✅ No tyres currently need replacement!"

    st.session_state.current_topic = "replacement"

    ranked = []

    for _, row in tyres.iterrows():
        avg_nsd = row["avg_nsd"]
        tyre_km = row["tyre_km"]
        std_nsd = row["standard_nsd"]

        nsd_used = std_nsd - avg_nsd
        wear_rate = (
            (nsd_used / tyre_km * 1000)
            if tyre_km > 0 else 0
        )

        priority_score = avg_nsd - (wear_rate * 2)

        rule = apply_business_rules("avg_nsd", avg_nsd)
        status = rule["status"] if rule else "Unknown"

        ranked.append({
            "tyre_id": row["tyre_id"],
            "vehicle_id": row["vehicle_id"],
            "avg_nsd": avg_nsd,
            "wear_rate": wear_rate,
            "status": status,
            "priority_score": priority_score
        })

    ranked.sort(key=lambda x: x["priority_score"])
    ranked = ranked[:limit]

    emoji = lambda s: {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴"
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
            f"| {idx} | {r['tyre_id']} | "
            f"{r['vehicle_id']} | {r['avg_nsd']} mm | "
            f"{r['wear_rate']:.3f} mm/1k km | "
            f"{emoji(r['status'])} {r['status']} |\n"
        )

    result += f"\n{get_confidence_label('business_rules')}"
    return result


# =====================================================
# FLEET ANALYTICS AI
# =====================================================
def generate_fleet_analytics_ai(tyres_df, fleet_total=None, view_label="displayed tyres"):
    try:
        total = len(tyres_df)

        risk_summary = {
            "Healthy": 0,
            "Moderate Wear": 0,
            "High Risk": 0,
            "Critical": 0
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
                "risk": risk
            })

        weights = {
            "Healthy": 100, "Moderate Wear": 60,
            "High Risk": 30, "Critical": 0
        }
        fleet_score = (
            sum(
                weights.get(d["status"], 50)
                for d in details
            ) / total
            if total > 0 else 0
        )

        fleet_line = (
            f"- Whole fleet size: {fleet_total} tyres"
            if fleet_total
            else "- Whole fleet size: not queried in this view"
        )

        extra_context = f"""
DATA SCOPE (verified — use ONLY this data):
- This view shows {total} {view_label} — a FILTERED SUBSET, not the whole fleet.
{fleet_line}
- Subset score (these {total} tyres only): {fleet_score:.0f}/100
- Risk breakdown of this subset: {risk_summary}
- Sample tyres: {details[:5]}

STRICT RULES:
- The {fleet_score:.0f}/100 score describes ONLY these {total} displayed tyres.
  Do NOT present it as the whole fleet's health, and do NOT generalize the
  entire fleet from this subset.
- Do NOT invent reasons for wear (pressure,
  alignment, etc.) unless explicitly in the data.
- Do NOT add fictional tyre IDs or vehicles.
- ONLY summarize and recommend based on the
  numbers above.
- Write like a senior engineer presenting to management —
  clear, factual, no filler.
"""

        prompt = f"""Analyze the {total} displayed tyres in 3 short sections.
Use ONLY the numbers provided. Be direct — no generic phrases.

## 📊 Displayed Tyres Score: {fleet_score:.0f}/100
(Make clear this is the score of the {total} shown tyres, not the whole fleet)

## 📋 Summary
(State the risk breakdown of these {total} tyres plainly in 2 sentences)

## 🚨 Priority Actions
(2-3 concrete actions based strictly on the data)

## 💡 Insight
(One forward-looking sentence — do not generalize the whole fleet)
"""

        return ai_respond(
            prompt,
            system_prompt=SYSTEM_IDENTITY,
            extra_context=extra_context,
            temperature=0.2
        )

    except Exception as e:
        return f"⚠️ Fleet analytics unavailable: {str(e)}"


# =====================================================
# HANDLE ANALYTICS (WITH FIXED PAGINATION)
# =====================================================
def handle_analytics_query(user_text, numbers):
    limit = ANALYTICS_PAGE_SIZE
    if numbers:
        try:
            limit = int(numbers[0])
        except (ValueError, IndexError):
            limit = ANALYTICS_PAGE_SIZE

    # Hard cap — never fetch more than 50
    limit = min(limit, ANALYTICS_HARD_CAP)

    min_nsd = None
    max_nsd = None
    text = user_text.lower()

    if any(
        w in text for w in
        ["risky", "critical", "unhealthy", "bad",
         "worst", "urgent", "unsafe"]
    ):
        max_nsd = 8
    elif any(
        w in text for w in ["healthy", "best", "good", "safe"]
    ):
        min_nsd = 15
    elif "below" in text and numbers:
        max_nsd = int(numbers[-1])
    elif "above" in text and numbers:
        min_nsd = int(numbers[-1])

    tyres = safe_get_tyres(
        limit=limit,
        min_nsd=min_nsd,
        max_nsd=max_nsd
    )

    st.session_state.current_topic = "analytics"

    if tyres.empty:
        return "❌ No tyres matching your criteria."

    # True fleet size (scoped to this user), so the view is never mistaken
    # for the whole fleet.
    try:
        fleet_total = safe_get_fleet_total()
    except Exception:
        fleet_total = None

    fleet_note = (
        f" of {fleet_total:,} in fleet" if fleet_total else ""
    )
    result = (
        f"## 📊 Fleet Tyre Analytics "
        f"(showing {len(tyres)}{fleet_note})\n\n"
    )
    result += (
        "| # | Tyre ID | Vehicle | NSD (mm) | Status |\n"
        "|---|---------|---------|----------|--------|\n"
    )

    emoji_map = {
        "Healthy": "✅", "Moderate Wear": "⚠️",
        "High Risk": "🟠", "Critical": "🔴"
    }

    for idx, (_, row) in enumerate(tyres.iterrows(), 1):
        rule = apply_business_rules("avg_nsd", row["avg_nsd"])
        status = rule["status"] if rule else "Unknown"
        em = emoji_map.get(status, "❓")
        result += (
            f"| {idx} | {row['tyre_id']} | "
            f"{row['vehicle_id']} | {row['avg_nsd']} | "
            f"{em} {status} |\n"
        )

    # ---- FIXED PAGINATION HINT ----
    if len(tyres) >= limit:
        if limit >= ANALYTICS_HARD_CAP:
            # Already at hard cap — suggest narrowing instead
            result += (
                f"\n> *Showing {limit} results (maximum per query). "
                f"Narrow results with NSD filters — "
                f"e.g. `tyres below 3mm` or "
                f"`how many tyres have 0 NSD`*\n"
            )
        else:
            next_n = min(limit + 10, ANALYTICS_HARD_CAP)
            result += (
                f"\n> *Showing top {limit} results. "
                f"Ask for more with `top {next_n} risky tyres`*\n"
            )

    result += f"\n{get_confidence_label('database')}\n"
    result += "\n---\n\n"

    view_label = "displayed tyres (filtered view)"
    ai_insight = generate_fleet_analytics_ai(
        tyres, fleet_total=fleet_total, view_label=view_label
    )
    result += ai_insight

    return result


# =====================================================
# HANDLE KNOWLEDGE QUERIES
# =====================================================
def handle_knowledge_query(user_input):

    lower = (
        user_input.lower().strip()
        .replace("alingment", "alignment")
        .replace("aligment", "alignment")
    )

    # -----------------------------
    # Cache
    # -----------------------------
    cached = _knowledge_cache.get(f"know_{lower}")
    if cached:
        return cached

    # -----------------------------
    # Build AI Context
    # -----------------------------
    context = build_context(
        query=user_input,
        intent="knowledge"
    )
    reasoning = determine_reasoning(
        query=user_input,
        intent="knowledge"
    )

    # -----------------------------
    # Convert Context → Prompt
    # -----------------------------
    prompt = build_prompt(
        prompt_type=reasoning,
        context=context
    )

    # -----------------------------
    # AI Response
    # -----------------------------
    response = ai_respond(
        prompt,
        temperature=0.3,
        use_cache=True
    )

    response += "\n\n🟡 **Confidence: Medium**"

    _knowledge_cache.set(
        f"know_{lower}",
        response
    )

    return response


# =====================================================
# HANDLE RECOMMENDATIONS
# =====================================================
def handle_recommendation_query(user_input):
    rag_context = ""
    try:
        rag_context = search_knowledge(user_input)
    except Exception:
        rag_context = ""

    extra_context = ""
    if rag_context:
        extra_context = f"\nKNOWLEDGE BASE:\n{rag_context}"

    if st.session_state.current_tyre_data is not None:
        data = st.session_state.current_tyre_data
        if not data.empty:
            extra_context += (
                f"\nCURRENT TYRE CONTEXT:\n"
                f"- Tyre: #{data['tyre_id'].iloc[0]}\n"
                f"- NSD: {data['avg_nsd'].iloc[0]} mm\n"
                f"- Vehicle: {data['vehicle_id'].iloc[0]}\n"
            )

    st.session_state.current_topic = "recommendation"

    prompt = f"""{user_input}

Give practical, actionable advice. If tyre context is available,
tailor advice to that specific tyre — don't be generic.

## ✅ Recommendation
(Step-by-step advice)

## 📊 Expected Impact
(What improvement to expect)

## ⚠️ Common Mistakes
(1-2 pitfalls to avoid)
"""


    response = ai_respond(
        prompt,
        extra_context=extra_context,
        temperature=0.4,
        use_cache=True
    )

    source = "knowledge_base" if rag_context else "ai_reasoning"
    response += f"\n\n{get_confidence_label(source)}"

    return response


# =====================================================
# MERGED KNOWLEDGE + DB HANDLER
# =====================================================
def handle_merged_knowledge(tyre_id, user_input):
    data = safe_get_tyre_data(tyre_id)

    tyre_context = ""
    if not data.empty:
        st.session_state.current_tyre_id = tyre_id
        st.session_state.current_tyre_data = data
        st.session_state.current_topic = "merged"

        avg_nsd = data["avg_nsd"].iloc[0]
        std_nsd = data["standard_nsd"].iloc[0]
        tyre_km = data["tyre_km"].iloc[0]
        nsd_used = std_nsd - avg_nsd
        wear_rate = (
            (nsd_used / tyre_km * 1000)
            if tyre_km > 0 else 0
        )

        rule = apply_business_rules("avg_nsd", avg_nsd)
        status = rule["status"] if rule else "Unknown"

        tyre_context = (
            f"TYRE DATA (verified):\n"
            f"- Tyre #{tyre_id}: NSD={avg_nsd}mm, "
            f"Status={status}, "
            f"WearRate={wear_rate:.3f} mm/1k km, "
            f"KM={tyre_km:,}\n"
        )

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
                f'Glossary "{term}": '
                f'{g.get("definition", "N/A")}'
            )
            break

    extra_context = tyre_context
    if glossary_context:
        extra_context += f"\n{glossary_context}"
    if rag_context:
        extra_context += f"\nKNOWLEDGE:\n{rag_context}"

    prompt = f"""{user_input}

You have both the tyre's actual data AND knowledge base information.
Combine them to give a specific, tailored recommendation for this exact tyre.
Do not be generic — refer to the actual numbers.

## 🛞 Tyre #{tyre_id} Situation
(Brief summary of current state using the actual data)

## ✅ Tailored Recommendation
(Specific advice for THIS tyre)

## 📊 Expected Outcome
(What will improve if they follow your advice)
"""

    response = ai_respond(
        prompt,
        extra_context=extra_context,
        temperature=0.3
    )

    response += f"\n\n{get_confidence_label('database')}"

    return response


# =====================================================
# HANDLE FOLLOW-UP QUERIES
# =====================================================
def handle_follow_up(user_input):
    lower = user_input.lower().strip()

    thanks = [
        "thanks", "thank you", "thx",
        "got it", "ok", "okay", "cool",
        "great", "nice", "perfect",
        "awesome", "wonderful"
    ]
    if any(w in lower for w in thanks):
        return (
            "You're welcome! 😊 "
            "Let me know if you need anything else."
        )

    extra_context = ""

    if st.session_state.current_tyre_data is not None:
        data = st.session_state.current_tyre_data
        if not data.empty:
            avg_nsd = data["avg_nsd"].iloc[0]
            std_nsd = data["standard_nsd"].iloc[0]
            tyre_km = data["tyre_km"].iloc[0]

            nsd_used = std_nsd - avg_nsd
            wear_rate = (
                (nsd_used / tyre_km * 1000)
                if tyre_km > 0 else 0
            )
            remaining = (
                int(avg_nsd / wear_rate * 1000)
                if wear_rate > 0 else 0
            )

            rule = apply_business_rules("avg_nsd", avg_nsd)
            status = rule["status"] if rule else "Unknown"
            risk = rule["risk"] if rule else "Unknown"
            action = rule["action"] if rule else "Manual review"

            extra_context += (
                f"\nCURRENT TYRE IN DISCUSSION "
                f"(verified sensor data):\n"
                f"- Tyre #{data['tyre_id'].iloc[0]}\n"
                f"- Vehicle: {data['vehicle_id'].iloc[0]}\n"
                f"- NSD: {avg_nsd} mm "
                f"(standard: {std_nsd} mm)\n"
                f"- KM: {tyre_km:,}\n"
                f"- Wear Rate: {wear_rate:.3f} mm/1k km\n"
                f"- Est. Remaining: ~{remaining:,} km\n"
                f"- Status: {status}\n"
                f"- Risk: {risk}\n"
                f"- Recommended Action: {action}\n"
                f"\nSTRICT: Use ONLY this data. "
                f"Do NOT invent additional details. "
                f"The Status is '{status}' and Risk is '{risk}' — "
                f"use these exact words, never change them.\n"
            )

    if st.session_state.current_topic:
        extra_context += (
            f"\nActive topic: "
            f"{st.session_state.current_topic}"
        )

    prompt = f"""{user_input}

The user is asking a follow-up. Use conversation history and tyre
context to answer coherently. Don't repeat what was already said —
add NEW value. Be direct and specific. If the user asks about
replacement, safety, or condition, base your answer strictly
on the tyre data above.
"""

    response = ai_respond(
        prompt,
        extra_context=extra_context,
        temperature=0.4
    )

    if st.session_state.current_tyre_data is not None:
        response += f"\n\n{get_confidence_label('database')}"
    else:
        response += f"\n\n{get_confidence_label('ai_reasoning')}"

    return response


# =====================================================
# HANDLE GREETING
# =====================================================
def handle_greeting(user_input):
    lower = user_input.lower().strip()

    if any(
        w in lower for w in
        ["who are you", "your name", "what are you"]
    ):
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

    if any(
        w in lower for w in
        ["what can you do", "help me", "help"]
    ):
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

    greetings = [
        "Hey! 👋 How can I help with your fleet today?",
        "Hello! 😊 Ready to help. What do you need?",
        "Hi there! 👋 Ask me about any tyre or fleet analytics!"
    ]

    return random.choice(greetings)


# =====================================================
# HANDLE DATABASE / CAPABILITY AWARENESS
# Grounded, app-specific answer — NOT a generic chatbot reply.
# =====================================================
def handle_db_info(user_input):
    return (
        "## 🗄️ What's in my database\n\n"
        "I'm grounded in this fleet's **live tyre management database** "
        "(not the general internet). I work with:\n\n"
        "| Data | What it covers |\n"
        "|------|----------------|\n"
        "| **Tyre records** | Each tyre's ID, vehicle/trailer mapping & position |\n"
        "| **NSD** | Non-Skid Depth per tyre (avg + individual readings) and standard NSD |\n"
        "| **PSI** | Tyre pressure readings |\n"
        "| **Usage** | Tyre KM, vehicle odometer, hours |\n"
        "| **Status & Risk** | Health classification from business rules (Healthy → Critical) |\n"
        "| **Wear & Life** | Computed wear rate and estimated remaining life |\n"
        "| **Actions** | Status changes / replacement history |\n"
        "| **Fleet analytics** | Counts, risk breakdowns, replacement ranking, predictions |\n"
        "| **Knowledge base** | Tyre engineering docs (RAG) + a curated tyre glossary |\n\n"
        "**Ask me things like:**\n"
        "- `show tyre 203` · `compare tyre 203 and 210`\n"
        "- `top 10 risky tyres` · `how many tyres have 0 NSD?`\n"
        "- `which tyres will fail next month?` · `top 5 to replace first`\n\n"
        "I only report what's actually in this data — I won't invent figures.\n\n"
        f"{get_confidence_label('database', True)}"
    )


# =====================================================
# HANDLE GENERAL QUERIES
# =====================================================

def handle_general_query(user_input):

    prompt = f"""
Question:
{user_input}

You are a highly intelligent assistant with strong knowledge of:
science, technology, engineering, coding,
business, history, economics, automobiles,
tyres, and general world knowledge.

Your job is to give answers that are:
accurate, practical, and easy to understand.

IMPORTANT RULES:
- Prefer factual correctness over sounding smart
- Never invent terms, fake facts, or made-up concepts
- If uncertain, clearly say so
- Explain in simple language
- Be concise but useful
- Avoid robotic AI filler
- Avoid unnecessary jargon
- Give examples only if helpful

If the question is technical:
→ explain step-by-step.

If the question compares things:
→ use bullet points or a table.

If the question asks "why":
→ explain cause → effect → solution.

Response style:

## 🔍 Explanation
(Main answer)

## 📌 Key Points
(Important facts)

## 💡 Practical Insight
(Real-world meaning or example if useful)

Keep the answer under 140 words.
"""

    response = ai_respond(
        prompt,
        temperature=0.35,
        use_cache=True
    )

    response += (
        f"\n\n"
        f"{get_confidence_label('general_ai')}"
    )

    return response




# =====================================================
# QUICK ACTIONS UI
# =====================================================
st.write("### ⚡ Quick Actions")

# Quick actions call handlers directly, so they are gated by capability too —
# disabled for users whose role∩plan doesn't include the module (a guest can
# never trigger fleet analytics/predictions this way).
_qa_user = st.session_state.user_context

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    if st.button(
        "🛞 Tyre Health",
        use_container_width=True,
        disabled=not _qa_user.can("analytics"),
    ):
        tyres = safe_get_tyres(limit=5, max_nsd=8)

        if tyres.empty:
            result = "✅ All tyres are healthy!"
        else:
            result = "## 🛞 Tyres Needing Attention\n\n"
            result += (
                "| Tyre | Vehicle | NSD | Status |\n"
                "|------|---------|-----|--------|\n"
            )
            for _, row in tyres.iterrows():
                rule = apply_business_rules(
                    "avg_nsd", row["avg_nsd"]
                )
                status = rule["status"] if rule else "Unknown"
                em = {
                    "Healthy": "✅",
                    "Moderate Wear": "⚠️",
                    "High Risk": "🟠",
                    "Critical": "🔴"
                }.get(status, "❓")
                result += (
                    f"| {row['tyre_id']} | "
                    f"{row['vehicle_id']} | "
                    f"{row['avg_nsd']} | "
                    f"{em} {status} |\n"
                )
            result += (
                "\n💡 *Type `show tyre <ID>` "
                "for full details*"
            )

        st.session_state.messages.append({
            "role": "assistant", "content": result
        })
        st.rerun()

with col2:
    if st.button(
        "📊 Analytics",
        use_container_width=True,
        disabled=not _qa_user.can("analytics"),
    ):
        with st.spinner("📊 Analyzing fleet..."):
            result = handle_analytics_query(
                "top 10 risky tyres", [10]
            )
        st.session_state.messages.append({
            "role": "assistant", "content": result
        })
        st.rerun()

with col3:
    if st.button(
        "🔮 Predictions",
        use_container_width=True,
        disabled=not _qa_user.can("predictions"),
    ):
        with st.spinner("🔮 Computing predictions..."):
            result = handle_predictive_maintenance()
        st.session_state.messages.append({
            "role": "assistant", "content": result
        })
        st.rerun()

with col4:
    if st.button(
        "🔧 Replace First",
        use_container_width=True,
        disabled=not _qa_user.can("predictions"),
    ):
        with st.spinner("🔧 Ranking replacements..."):
            result = handle_replacement_ranking([5])
        st.session_state.messages.append({
            "role": "assistant", "content": result
        })
        st.rerun()

with col5:
    if st.button("📘 Knowledge", use_container_width=True):
        st.session_state.messages.append({
            "role": "assistant",
            "content": """## 📘 Tyre Knowledge Base

**Basics:** `What is NSD?` · `What is shoulder wear?` · `Radial vs nylon?`

**Maintenance:** `How to improve NSD?` · `Prevent uneven wear?` · `Best rotation practice?`

**Troubleshooting:** `Why center wear?` · `What causes tyre bursts?` · `Detect alignment issues?`

**Fleet Counts:** `How many tyres have 0 NSD?` · `Total tyres below 3mm`

Just type your question! 🧠"""
        })
        st.rerun()


# =====================================================
# CHAT HISTORY
# =====================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# =====================================================
# CHAT INPUT
# =====================================================
user_input = st.chat_input(
    "Ask me anything about tyres, fleet health, "
    "predictions, or maintenance..."
)


# =====================================================
# MAIN CHAT ENGINE
# =====================================================
if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    query_lower = (
        user_input.lower().strip()
        .replace("alingment", "alignment")
        .replace("aligment", "alignment")
        .replace("alignement", "alignment")
    )

    # Detect the reply language for THIS turn (English / Hindi / Hinglish).
    # build_conversation_context reads this for every AI call this turn.
    st.session_state.current_language = detect_language(user_input)

    # Detect intent FIRST — all routing flows from here
    intent, confidence, metadata = detect_query_intent(user_input)
    st.session_state.last_intent = intent

    # =====================================================
    # ACCESS GATE — permission + rate limit BEFORE the AI
    # pipeline. Runs on the cheap regex intent only; no DB,
    # RAG, or LLM work happens for a denied request.
    # =====================================================
    _turn_start = time.time()
    _user = st.session_state.user_context
    _today_iso = date.today().isoformat()
    _decision = access_gate.check_access(_user, intent)

    if not _decision.allowed:
        st.session_state.messages.append({
            "role": "assistant",
            "content": _decision.message
        })
        st.rerun()

    # =====================================================
    # DATABASE AUTHORIZATION + UNIVERSAL PLANNER
    # Independent of the gate (defense in depth): re-validates the capability
    # for the data domain and resolves the row-level scope. A request that is
    # allowed at module level but has no reachable rows (e.g. an org user with
    # no entity, or an assigned user with nothing assigned) is denied HERE,
    # before any SQL is generated. Non-DB intents pass straight through.
    # =====================================================
    _plan = access_planner.plan(_user, intent, metadata)
    if _plan.requires_db and not _plan.allowed:
        st.session_state.messages.append({
            "role": "assistant",
            "content": _plan.message or "🔒 Access denied."
        })
        st.rerun()

    # =====================================================
    # GLOSSARY ROUTER (non‑DB knowledge)
    # =====================================================
    glossary_hit = False

    if intent == "knowledge":   
        _skip_glossary = bool(re.search(
            r"\b(how\s+many|total|count|number\s+of|"
            r"below|above|under|over|show|list|top\s+\d+)\b",
            query_lower
        ))

        if not _skip_glossary:
            glossary_map = {
                "nsd": "nsd",
                "non skid depth": "nsd",
                "tread depth": "nsd",
                "radial": "radial tyre",
                "radial tyre": "radial tyre",
                "bias": "bias tyre",
                "bias tyre": "bias tyre",
                "shoulder wear": "shoulder wear",
                "center wear": "center wear",
            }

            glossary_context_parts = []

            for key, glossary_key in glossary_map.items():
                if key in query_lower:
                    glossary_item = TYRE_GLOSSARY.get(glossary_key)

                    if glossary_item:
                        definition = glossary_item.get("definition", "")
                        importance = glossary_item.get("importance", "")

                        glossary_context_parts.append(
                            f"""
Tyre Term: {glossary_key}

Definition:
{definition}

Importance:
{importance}
"""
                        )

            if glossary_context_parts:
                glossary_context = "\n\n".join(glossary_context_parts)

                with st.spinner("📘 Analyzing knowledge..."):
                    answer = ai_respond(
                        f"""
User Question:
{user_input}

You are a senior tyre engineer.

Use the glossary information as supporting context.

IMPORTANT:
- Answer the user's actual question
- Do NOT simply repeat glossary definitions
- Explain relationships between concepts
- Compare concepts when needed
- Give practical fleet examples when useful
- Be technically accurate
- Keep the answer concise but informative
""",
                        extra_context=glossary_context,
                        temperature=0.3,
                        use_cache=True
                    )

                answer += (
                    "\n\n🟢 Confidence: High — "
                    "Glossary + AI Reasoning"
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

                glossary_hit = True

    # =====================================================
    # ORCHESTRATOR ROUTING (NEW)
    # For DB intents, use the orchestrator. It handles all
    # the semantic planning → execution → SQL → DB → formatting.
    # =====================================================
    orchestrator_handled = False

    if not glossary_hit and is_db_intent(intent):
        # ---------- DEBUG: Orchestrator object inspection ----------
        orchestrator = get_orchestrator()
        
        import inspect
        print("\n" + "="*80)
        print("ORCHESTRATOR OBJECT")
        print("Object      :", orchestrator)
        print("Class       :", orchestrator.__class__)
        print("File        :", inspect.getfile(orchestrator.__class__))
        print("="*80)
        
        print("\nPROCESS INFORMATION")
        print("Function    :", orchestrator.process)
        print("Module      :", orchestrator.process.__module__)
        print("Qualname    :", orchestrator.process.__qualname__)
        print("="*80)
        
        print("\nPROCESS SOURCE")
        try:
            print(inspect.getsource(orchestrator.process))
        except Exception as e:
            print("Could not get source:", e)
        print("="*80)
        
        print("\nCALLING process()")
        
        answer = orchestrator.process(
            user_query=user_input,
            user_context=_user,
            session=_user.session,
            ai_fn=ai_respond,
        )
        
        print("\nRETURNED FROM process()")
        print("Answer =", answer)
        print("Answer Type =", type(answer))
        print("="*80)
        
        if answer is not None:
            orchestrator_handled = True
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })
            # Skip all legacy handlers

    # =====================================================
    # LEGACY HANDLERS (only if glossary and orchestrator didn't handle)
    # =====================================================
    if not glossary_hit and not orchestrator_handled:
        try:
            # ---- COUNT QUERY ----
            if intent == "count_query":
                numbers = metadata.get("numbers", [])
                with st.spinner("📊 Counting tyres..."):
                    answer = handle_count_query(user_input, numbers)

            # ---- TYRE LOOKUP ----
            elif intent == "tyre_lookup":
                tyre_id = metadata.get("tyre_id")
                if not tyre_id:
                    m = re.search(r"\d+", user_input)
                    tyre_id = m.group() if m else None

                if tyre_id:
                    with st.spinner(f"🛞 Analyzing tyre #{tyre_id}..."):
                        answer = handle_tyre_query(tyre_id)
                else:
                    answer = (
                        "🤔 Please provide a tyre ID — "
                        "e.g. `show tyre 203`"
                    )

            # ---- COMPARE ----
            elif intent == "compare":
                id1 = metadata["tyre_id_1"]
                id2 = metadata["tyre_id_2"]
                with st.spinner(f"🔄 Comparing #{id1} vs #{id2}..."):
                    answer = handle_tyre_comparison(id1, id2)

            # ---- PREDICTIVE ----
            elif intent == "predictive":
                with st.spinner("🔮 Computing predictions..."):
                    answer = handle_predictive_maintenance()

            # ---- REPLACEMENT RANKING ----
            elif intent == "replacement_rank":
                numbers = metadata.get("numbers", [])
                with st.spinner("🔧 Ranking replacements..."):
                    answer = handle_replacement_ranking(numbers)

            # ---- ANALYTICS ----
            elif intent == "analytics":
                numbers = metadata.get(
                    "numbers",
                    re.findall(r"\d+", user_input)
                )
                with st.spinner("📊 Crunching fleet data..."):
                    answer = handle_analytics_query(user_input, numbers)

            # ---- MERGED KNOWLEDGE + DB ----
            elif intent == "merged_knowledge":
                tyre_id = metadata.get("tyre_id")
                with st.spinner("🧠 Analyzing..."):
                    answer = handle_merged_knowledge(tyre_id, user_input)

            # ---- RECOMMENDATION ----
            elif intent == "recommendation":
                with st.spinner("🔧 Preparing recommendations..."):
                    answer = handle_recommendation_query(user_input)

            # ---- KNOWLEDGE (pure knowledge, already handled by glossary above) ----
            elif intent == "knowledge":
                with st.spinner("📘 Searching knowledge..."):
                    answer = handle_knowledge_query(user_input)

            # ---- FOLLOW-UP ----
            elif intent == "follow_up":
                with st.spinner("🤖 Thinking..."):
                    answer = handle_follow_up(user_input)

            # ---- DATABASE / CAPABILITY AWARENESS ----
            elif intent == "db_info":
                answer = handle_db_info(user_input)

            # ---- GREETING ----
            elif intent == "greeting":
                answer = handle_greeting(user_input)

            # ---- UNIVERSAL DATABASE QUERY (any table) ----
            elif intent == "db_query":
                with st.spinner("🔎 Searching the database..."):
                    answer = handle_db_query(
                        user_input, _user, _user.session, ai_fn=ai_respond
                    )

            # ---- GENERAL ----
            else:
                with st.spinner("🤖 Thinking..."):
                    answer = handle_general_query(user_input)

            # Multi-intent: a greeting led a substantive request
            # ("hello how is my tyre 203") — prepend the greeting.
            if metadata.get("greeting_prefix") and isinstance(answer, str):
                hello = {
                    "hindi": "नमस्ते 👋\n\n",
                    "hinglish": "Namaste 👋\n\n",
                }.get(st.session_state.current_language, "Hello 👋\n\n")
                answer = hello + answer

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer
            })

        except Exception as e:
            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    f"⚠️ Something went wrong: {str(e)}\n\n"
                    "Please try again or rephrase."
                )
            })

    # =====================================================
    # POST-PIPELINE: consume quota + record session memory
    # =====================================================
    if _decision.consume_quota:
        access_rl.record_request(
            _user.user_id, _today_iso, datetime.now().isoformat()
        )
    access_rl.record_response_time(
        _user.user_id, _today_iso, (time.time() - _turn_start) * 1000
    )

    if _user.session is not None:
        _last = (
            st.session_state.messages[-1]["content"]
            if st.session_state.messages
            else ""
        )
        _tids = []
        for _k in ("tyre_id", "tyre_id_1", "tyre_id_2"):
            if metadata.get(_k):
                _tids.append(str(metadata[_k]))
        _user.session.language = st.session_state.current_language
        _user.session.current_topic = st.session_state.current_topic
        _user.session.active_tyre = (
            st.session_state.current_tyre_id or _user.session.active_tyre
        )
        _user.session.record_turn(MemoryTurn(
            timestamp=datetime.now().isoformat(),
            user_query=user_input,
            assistant_response=_last,
            intent=intent,
            entities=dict(metadata),
            tyre_ids=_tids,
            confidence=str(confidence),
        ))

    st.rerun()


# =====================================================
# SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("### 🧠 Session Context")

    if st.session_state.current_tyre_id:
        st.info(
            f"🛞 Active Tyre: "
            f"**#{st.session_state.current_tyre_id}**"
        )

        if st.session_state.current_tyre_data is not None:
            data = st.session_state.current_tyre_data
            if not data.empty:
                nsd = data["avg_nsd"].iloc[0]
                rule = apply_business_rules("avg_nsd", nsd)
                if rule:
                    st.caption(
                        f"NSD: {nsd} mm · {rule['status']}"
                    )
    else:
        st.caption("No tyre selected")

    if st.session_state.current_topic:
        labels = {
            "tyre_health": "🛞 Tyre Health",
            "analytics": "📊 Analytics",
            "knowledge": "📘 Knowledge",
            "recommendation": "🔧 Recommendations",
            "predictive": "🔮 Predictions",
            "replacement": "🔧 Replacements",
            "merged": "🧠 Tyre + Knowledge",
            "general": "🌍 General"
        }
        st.caption(
            f"Topic: {labels.get(st.session_state.current_topic, st.session_state.current_topic)}"
        )

    st.markdown("---")
    st.caption(
        f"💬 Messages: {len(st.session_state.messages)}"
    )
    st.caption(f"🤖 Model: `{OLLAMA_MODEL}`")

    st.markdown("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = [
            st.session_state.messages[0]
        ]
        st.session_state.current_tyre_id = None
        st.session_state.current_tyre_data = None
        st.session_state.current_topic = None
        st.session_state.last_intent = None
        st.session_state.analytics_page = 0
        # Also forget the guest's persisted transcript so the cleared state
        # survives a refresh (otherwise the old conversation would reload).
        _uc_clear = st.session_state.get("user_context")
        if _uc_clear is not None and getattr(_uc_clear, "is_guest", False):
            if _uc_clear.session is not None:
                _uc_clear.session.clear()
            conversation_store.clear(st.session_state.guest_id)
        _db_cache.clear()
        _knowledge_cache.clear()
        _ai_cache.clear()
        st.rerun()

    if st.button("🔄 Clear Cache", use_container_width=True):
        _db_cache.clear()
        _knowledge_cache.clear()
        _ai_cache.clear()
        st.toast("Cache cleared!", icon="🔄")


# =====================================================
# PERSIST GUEST CONVERSATION (runs at the end of every rerun)
# Saves the current guest's transcript + session memory keyed by the stable URL
# id, so a browser refresh restores history and context (quota is persisted
# separately by the rate limiter). No-op for logged-in users.
# =====================================================
_uc_persist = st.session_state.get("user_context")
if _uc_persist is not None and getattr(_uc_persist, "is_guest", False):
    conversation_store.save(
        st.session_state.guest_id,
        st.session_state.get("messages", []),
        _uc_persist.session,
    )