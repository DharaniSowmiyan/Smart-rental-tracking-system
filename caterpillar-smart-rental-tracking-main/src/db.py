import sqlite3
import pandas as pd
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
import config


def connect():
    con = sqlite3.connect(config.DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    sql = config.SCHEMA_PATH.read_text()
    con = connect()
    try:
        con.executescript(sql)
        con.commit()
    finally:
        con.close()


RUNTIME_DDL = """
CREATE TABLE IF NOT EXISTS notification_outbox (
    notification_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_key        TEXT NOT NULL,
    as_of            TEXT NOT NULL,
    equipment_id     TEXT,
    site_id          TEXT,
    reason           TEXT NOT NULL,
    detail           TEXT,
    channel          TEXT NOT NULL DEFAULT 'email',
    recipient        TEXT NOT NULL,
    message          TEXT,
    sent_at          TEXT NOT NULL,
    UNIQUE(alert_key, as_of)
);
CREATE INDEX IF NOT EXISTS ix_outbox_as_of ON notification_outbox(as_of);
"""


def ensure_runtime_tables():
    """Create runtime tables on existing databases built before outbox existed."""
    con = connect()
    try:
        con.executescript(RUNTIME_DDL)
        con.commit()
    finally:
        con.close()


def outbox_sent_keys(as_of):
    con = connect()
    try:
        rows = con.execute(
            "select alert_key from notification_outbox where as_of = ?",
            (str(as_of),)).fetchall()
        return [r[0] for r in rows]
    finally:
        con.close()


def outbox_list(as_of=None, limit=200):
    con = connect()
    try:
        if as_of is not None:
            q = ("select notification_id, alert_key, as_of, equipment_id, site_id,"
                 " reason, detail, channel, recipient, message, sent_at"
                 " from notification_outbox where as_of <= ?"
                 " order by sent_at desc limit ?")
            return pd.read_sql_query(q, con, params=(str(as_of), limit))
        q = ("select notification_id, alert_key, as_of, equipment_id, site_id,"
             " reason, detail, channel, recipient, message, sent_at"
             " from notification_outbox order by sent_at desc limit ?")
        return pd.read_sql_query(q, con, params=(limit,))
    finally:
        con.close()


def outbox_insert(row):
    con = connect()
    try:
        cur = con.execute(
            "insert into notification_outbox"
            " (alert_key, as_of, equipment_id, site_id, reason, detail,"
            "  channel, recipient, message, sent_at)"
            " values (?,?,?,?,?,?,?,?,?,?)",
            (row["alert_key"], row["as_of"], row.get("equipment_id"),
             row.get("site_id"), row["reason"], row.get("detail"),
             row.get("channel", "email"), row["recipient"],
             row.get("message"), row["sent_at"]))
        con.commit()
        return int(cur.lastrowid)
    finally:
        con.close()


def query(sql, params=None, as_of=None, timeless=False):
    """Single read path. Every date-aware query must carry :as_of."""
    if not timeless:
        if as_of is None:
            raise ValueError(
                "query() needs as_of, or timeless=True for date-free reads"
            )
        if ":as_of" not in sql:
            raise ValueError(
                "as_of given but SQL has no :as_of filter - the gate would leak"
            )
    params = dict(params or {})
    if as_of is not None:
        params["as_of"] = str(as_of)
    con = connect()
    try:
        return pd.read_sql_query(sql, con, params=params)
    finally:
        con.close()


def execute(sql, rows):
    con = connect()
    try:
        con.executemany(sql, rows)
        con.commit()
    finally:
        con.close()

# ---------------------------------------------------------- frame loading
FRAME_SQL = {
    "equipment": "select equipment_id, type, rate_per_day from equipment",
    "site": "select site_id, site_name from site",
    "rental": ("select rental_id, equipment_id, site_id, check_in_date,"
               " expected_return_date, check_out_date from rental"),
    "usage": ("select rental_id, log_date, engine_hours, idle_hours,"
              " fuel_used, operator_id from usage_log"),
}


def load_frames():
    """
    Load the four working frames. Deliberately unfiltered - the sim-date gate
    lives in metrics.usage_window() and metrics.rental_state(), which are pure
    and tested. Loading once and slicing in pandas is ~40x faster than
    re-querying per replay tick.

    planted_label is NOT selected. It is the answer key; only the scoring
    path in detect.py may read it, and it reads it separately.
    """
    con = connect()
    try:
        return {k: pd.read_sql_query(v, con) for k, v in FRAME_SQL.items()}
    finally:
        con.close()


def load_labels():
    """Answer key. Scoring only - never a feature."""
    con = connect()
    try:
        return {
            "rental": pd.read_sql_query(
                "select rental_id, planted_label from rental"
                " where planted_label is not null", con),
            "usage": pd.read_sql_query(
                "select rental_id, log_date, planted_label from usage_log"
                " where planted_label is not null", con),
        }
    finally:
        con.close()