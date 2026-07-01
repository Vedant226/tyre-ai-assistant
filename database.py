# =====================================================
# IMPORTS
# =====================================================
from sqlalchemy import (
    create_engine,
    text
)

from sqlalchemy.exc import (
    SQLAlchemyError,
    OperationalError
)

from dotenv import (
    load_dotenv
)

from functools import (
    lru_cache
)

import pandas as pd
import os
import time


# =====================================================
# LOAD ENV VARIABLES
# =====================================================
load_dotenv()


# =====================================================
# DATABASE CREDENTIALS
# =====================================================
DB_HOST = os.getenv("DB_HOST")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_NAME = os.getenv("DB_NAME")
DB_PORT = os.getenv("DB_PORT")


# =====================================================
# DATABASE URL
# =====================================================
DATABASE_URL = (
    f"mysql+pymysql://"
    f"{DB_USER}:{DB_PASSWORD}"
    f"@{DB_HOST}:{DB_PORT}"
    f"/{DB_NAME}"
)


# =====================================================
# INDUSTRY LEVEL ENGINE
# =====================================================
@lru_cache(maxsize=1)
def get_engine():

    return create_engine(

        DATABASE_URL,

        # -------------------------
        # CONNECTION POOLING
        # -------------------------
        pool_size=10,
        max_overflow=20,

        # -------------------------
        # CONNECTION STABILITY
        # -------------------------
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_timeout=30,

        # -------------------------
        # MYSQL TIMEOUTS
        # -------------------------
        connect_args={
            "connect_timeout": 15,
            "read_timeout": 30,
            "write_timeout": 30
        },

        # -------------------------
        # PERFORMANCE
        # -------------------------
        echo=False,
        future=True
    )


engine = get_engine()


# =====================================================
# CLEAN DATAFRAME TYPES
# =====================================================
def clean_dataframe(df):

    if df.empty:
        return df

    # -------------------------
    # NUMERIC COLUMNS
    # -------------------------
    numeric_columns = [

        "avg_nsd",
        "standard_nsd",
        "tyre_km",
        "vehicle_odometer",
        "vehicle_id",
        "tyre_id",
        "id"
    ]

    for col in numeric_columns:

        if col in df.columns:

            df[col] = pd.to_numeric(

                df[col],

                errors="coerce"

            ).fillna(0)

    # -------------------------
    # STRING COLUMNS
    # -------------------------
    string_columns = [

        "position",
        "condition",
        "risk_level",
        "recommended_action"
    ]

    for col in string_columns:

        if col in df.columns:

            df[col] = (

                df[col]
                .fillna("")
                .astype(str)
                .str.strip()
            )

    return df


# =====================================================
# SAFE QUERY EXECUTION
# AUTO RETRY
# =====================================================
def execute_query(

    query,
    params=None,
    retries=3
):

    for attempt in range(retries):

        try:

            with engine.connect() as conn:

                df = pd.read_sql(

                    text(query),
                    conn,
                    params=params
                )

            return clean_dataframe(
                df
            )

        except (

            OperationalError,
            SQLAlchemyError

        ) as e:

            print(
                f"DB Error "
                f"(Attempt "
                f"{attempt+1}/"
                f"{retries}): "
                f"{str(e)}"
            )

            # -------------------------
            # RETRY
            # -------------------------
            if (
                attempt
                < retries - 1
            ):

                time.sleep(2)

            else:

                raise Exception(
                    "Database temporarily "
                    "unavailable."
                )


# =====================================================
# ROW-LEVEL SECURITY HELPER
# =====================================================
# A `scope` is any object exposing `.where(alias) -> (sql_fragment, params)`
# (see access/data_scope.DataScope). database.py stays decoupled from the
# access layer: it only duck-types this one method. scope=None means
# "no restriction" so every existing caller keeps its behaviour unchanged.
def _apply_scope(scope, alias="t"):
    if scope is None:
        return "", {}
    frag, params = scope.where(alias)
    return frag, dict(params)


# =====================================================
# SCHEMA INTROSPECTION (for the schema-aware planner)
# =====================================================
@lru_cache(maxsize=1)
def get_schema_map():
    """Return {table_name: [column, ...]} for the whole database.

    Cached for the process lifetime; lets the planner verify a domain's base
    table and scope columns exist before generating SQL, so the system is
    schema-aware rather than hard-coded to specific tables.
    """
    query = """
    SELECT TABLE_NAME, COLUMN_NAME
    FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = DATABASE()
    ORDER BY TABLE_NAME, ORDINAL_POSITION
    """
    df = execute_query(query)
    out = {}
    if df is None or df.empty:
        return out
    tcol = "TABLE_NAME" if "TABLE_NAME" in df.columns else df.columns[0]
    ccol = "COLUMN_NAME" if "COLUMN_NAME" in df.columns else df.columns[1]
    for _, row in df.iterrows():
        out.setdefault(str(row[tcol]), []).append(str(row[ccol]))
    return out


def table_exists(table):
    return table in get_schema_map()


def table_columns(table):
    return get_schema_map().get(table, [])


# =====================================================
# DB HEALTH CHECK
# =====================================================
def test_connection():

    try:

        query = """
        SELECT 1
        """

        execute_query(
            query
        )

        return True

    except Exception:

        return False


# =====================================================
# GET SINGLE TYRE DATA
# =====================================================
def get_tyre_data(
    tyre_id,
    scope=None,
):

    # Row-level security: a tyre outside the user's scope returns no row,
    # so the caller (handler) reports "not found" without leaking existence.
    scope_sql, scope_params = _apply_scope(scope, alias="")

    query = f"""
        SELECT *
        FROM tyre_history_log
        WHERE tyre_id = :tyre_id
        {scope_sql}
        ORDER BY id DESC
        LIMIT 1
    """

    params = {"tyre_id": tyre_id}
    params.update(scope_params)

    return execute_query(
        query,
        params=params,
    )


# =====================================================
# GET TYRES
# LATEST STATE ONLY
# =====================================================
def get_tyres(

    limit=10,
    min_nsd=None,
    max_nsd=None,
    sort_by="avg_nsd",
    sort_order="ASC",
    scope=None,
):

    # -------------------------
    # SAFE SORTING
    # -------------------------
    allowed_sort_columns = [

        "avg_nsd",
        "tyre_km",
        "vehicle_odometer",
        "tyre_id",
        "vehicle_id"
    ]

    if (
        sort_by
        not in
        allowed_sort_columns
    ):

        sort_by = (
            "avg_nsd"
        )

    if (
        sort_order.upper()
        not in
        [
            "ASC",
            "DESC"
        ]
    ):

        sort_order = (
            "ASC"
        )

    # -------------------------
    # QUERY
    # -------------------------
    query = f"""
    SELECT t.*

    FROM tyre_history_log t

    INNER JOIN (

        SELECT
            tyre_id,
            MAX(id)
            AS latest_id

        FROM
            tyre_history_log

        GROUP BY
            tyre_id

    ) latest

    ON t.id =
    latest.latest_id

    WHERE 1=1
    """

    # Row-level security — restrict to rows this user may see.
    scope_sql, scope_params = _apply_scope(scope, alias="t")
    query += scope_sql

    params = {}
    params.update(scope_params)

    # -------------------------
    # FILTERS
    # -------------------------
    if (
        min_nsd
        is not None
    ):

        query += """
        AND t.avg_nsd
        >= :min_nsd
        """

        params[
            "min_nsd"
        ] = min_nsd

    if (
        max_nsd
        is not None
    ):

        query += """
        AND t.avg_nsd
        <= :max_nsd
        """

        params[
            "max_nsd"
        ] = max_nsd

    # -------------------------
    # SORTING
    # -------------------------
    query += f"""
    ORDER BY
    t.{sort_by}
    {sort_order}

    LIMIT :limit
    """

    params[
        "limit"
    ] = limit

    return execute_query(

        query,

        params=params
    )


# =====================================================
# FLEET COUNT — latest state per tyre
# =====================================================
def _latest_tyres_base_query():
    return """
    SELECT t.*
    FROM tyre_history_log t
    INNER JOIN (
        SELECT tyre_id, MAX(id) AS latest_id
        FROM tyre_history_log
        GROUP BY tyre_id
    ) latest ON t.id = latest.latest_id
    WHERE 1=1
    """


def count_tyres(
    min_nsd=None,
    max_nsd=None,
    exact_nsd=None,
    scope=None,
):
    """Count tyres matching NSD filters on latest snapshot."""
    query = _latest_tyres_base_query()
    scope_sql, params = _apply_scope(scope, alias="t")
    query += scope_sql

    if exact_nsd is not None:
        query += " AND t.avg_nsd = :exact_nsd"
        params["exact_nsd"] = exact_nsd
    else:
        if min_nsd is not None:
            query += " AND t.avg_nsd >= :min_nsd"
            params["min_nsd"] = min_nsd
        if max_nsd is not None:
            query += " AND t.avg_nsd <= :max_nsd"
            params["max_nsd"] = max_nsd

    query = f"SELECT COUNT(*) AS cnt FROM ({query}) AS fleet"
    df = execute_query(query, params=params)
    if df.empty:
        return 0
    return int(df["cnt"].iloc[0])


def get_fleet_total(scope=None):
    scope_sql, params = _apply_scope(scope, alias="t")
    query = f"""
    SELECT COUNT(*) AS cnt FROM (
        {_latest_tyres_base_query()}{scope_sql}
    ) AS fleet
    """
    df = execute_query(query, params=params)
    if df.empty:
        return 0
    return int(df["cnt"].iloc[0])


def get_tyres_sample(
    min_nsd=None,
    max_nsd=None,
    exact_nsd=None,
    limit=10,
    sort_by="avg_nsd",
    sort_order="ASC",
    scope=None,
):
    """Fetch sample tyres for count display."""
    allowed_sort = {
        "avg_nsd", "tyre_km", "vehicle_odometer", "tyre_id", "vehicle_id"
    }
    if sort_by not in allowed_sort:
        sort_by = "avg_nsd"
    if sort_order.upper() not in ("ASC", "DESC"):
        sort_order = "ASC"

    query = _latest_tyres_base_query()
    scope_sql, scope_params = _apply_scope(scope, alias="t")
    query += scope_sql
    params = {"limit": limit}
    params.update(scope_params)

    if exact_nsd is not None:
        query += " AND t.avg_nsd = :exact_nsd"
        params["exact_nsd"] = exact_nsd
    else:
        if min_nsd is not None:
            query += " AND t.avg_nsd >= :min_nsd"
            params["min_nsd"] = min_nsd
        if max_nsd is not None:
            query += " AND t.avg_nsd <= :max_nsd"
            params["max_nsd"] = max_nsd

    query += f" ORDER BY t.{sort_by} {sort_order} LIMIT :limit"
    return execute_query(query, params=params)


def get_tyre_columns():
    """Return column names available in tyre_history_log."""
    query = """
    SELECT COLUMN_NAME
    FROM INFORMATION_SCHEMA.COLUMNS
    WHERE TABLE_SCHEMA = DATABASE()
      AND TABLE_NAME = 'tyre_history_log'
    ORDER BY ORDINAL_POSITION
    """
    df = execute_query(query)
    if df.empty:
        return []
    col = "COLUMN_NAME" if "COLUMN_NAME" in df.columns else df.columns[0]
    return [str(c).lower() for c in df[col].tolist()]


# User-facing attribute aliases → possible DB column names
ATTRIBUTE_COLUMN_MAP = {
    "company": (
        "company", "company_name", "manufacturer", "brand",
        "make", "supplier", "vendor", "tyre_company",
    ),
    "brand": (
        "brand", "company", "company_name", "manufacturer", "make",
    ),
    "manufacturer": (
        "manufacturer", "company", "company_name", "brand", "make",
    ),
    "model": (
        "model", "tyre_model", "model_name", "type", "tyre_type",
    ),
    "vehicle": (
        "vehicle_id", "vehicle", "vehicle_number", "truck_id",
    ),
    "position": (
        "position", "tyre_position", "wheel_position", "axle_position",
    ),
    "condition": ("condition", "tyre_condition", "status"),
    "risk": ("risk_level", "risk", "risk_status"),
}


def resolve_attribute_column(attribute_key, available_columns):
    """Map user attribute term to an existing DB column."""
    aliases = ATTRIBUTE_COLUMN_MAP.get(attribute_key, (attribute_key,))
    available = set(available_columns)
    for alias in aliases:
        if alias.lower() in available:
            return alias.lower()
    return None


def get_tyre_attribute_value(tyre_id, attribute_key):
    """
    Look up a single attribute for a tyre from latest snapshot.
    Returns (column_name, value) or (None, None) if unavailable.
    """
    data = get_tyre_data(tyre_id)
    if data.empty:
        return None, None, data

    columns = get_tyre_columns()
    if not columns:
        columns = [c.lower() for c in data.columns]

    col = resolve_attribute_column(attribute_key, columns)
    if col is None:
        return None, None, data

    actual_col = col
    for c in data.columns:
        if c.lower() == col:
            actual_col = c
            break

    value = data[actual_col].iloc[0]
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return actual_col, None, data
    if str(value).strip() == "":
        return actual_col, None, data

    return actual_col, value, data

