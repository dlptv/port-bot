import sqlite3
import os
import logging
from datetime import datetime, timedelta

import yaml

logger = logging.getLogger(__name__)

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "portfolio.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS indicators (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    indicator_code TEXT NOT NULL,
    indicator_name TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT,
    date TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    UNIQUE(source, indicator_code, date)
);

CREATE TABLE IF NOT EXISTS filings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    filing_type TEXT NOT NULL,
    filed_date TEXT NOT NULL,
    period_of_report TEXT,
    accession_number TEXT UNIQUE,
    url TEXT NOT NULL,
    raw_text TEXT,
    analysis TEXT,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL UNIQUE,
    published_date TEXT NOT NULL,
    raw_text TEXT,
    analysis TEXT,
    relevance_score REAL,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS digests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date TEXT NOT NULL,
    digest_type TEXT NOT NULL,
    content TEXT NOT NULL,
    sent_at TEXT
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    portfolio_impact TEXT,
    created_at TEXT NOT NULL,
    sent_at TEXT
);

CREATE TABLE IF NOT EXISTS portfolio_holdings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    name TEXT NOT NULL,
    shares REAL,
    value_eur REAL NOT NULL,
    allocation_pct REAL,
    type TEXT NOT NULL,
    currency TEXT DEFAULT 'EUR',
    sectors TEXT,
    notes TEXT,
    updated_at TEXT NOT NULL,
    UNIQUE(ticker)
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_type TEXT NOT NULL,
    signal_key TEXT NOT NULL,
    signal_data TEXT,
    recommendation_text TEXT NOT NULL,
    confidence TEXT,
    created_at TEXT NOT NULL,
    sent_at TEXT
);

CREATE TABLE IF NOT EXISTS portfolio_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    macro_fingerprint TEXT NOT NULL,
    recommendation_summary TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tracked_tickers (
    ticker TEXT PRIMARY KEY,
    name TEXT,
    currency TEXT,
    source TEXT NOT NULL,
    first_seen TEXT NOT NULL,
    last_seen TEXT,
    active INTEGER DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_indicators_code_date ON indicators(indicator_code, date);
CREATE INDEX IF NOT EXISTS idx_filings_ticker ON filings(ticker, filed_date);
CREATE INDEX IF NOT EXISTS idx_policy_source ON policy_events(source, published_date);
CREATE INDEX IF NOT EXISTS idx_rec_signal ON recommendations(signal_type, signal_key, created_at);
CREATE INDEX IF NOT EXISTS idx_portfolio_state_created ON portfolio_state(created_at);

CREATE TABLE IF NOT EXISTS backtest_predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    as_of_date TEXT NOT NULL,
    run_at TEXT NOT NULL,
    signal_context TEXT NOT NULL,
    recommendation_text TEXT NOT NULL,
    confidence TEXT,
    outcome_note TEXT,
    outcome_evaluated_at TEXT,
    outcome_correct INTEGER
);

CREATE INDEX IF NOT EXISTS idx_backtest_date ON backtest_predictions(as_of_date);
"""

CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")


def get_connection() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    conn = get_connection()
    try:
        conn.executescript(SCHEMA)
        conn.commit()
        logger.info("Database initialized at %s", DB_PATH)

        # Seed portfolio_holdings from config.yaml if table is empty
        row = conn.execute("SELECT COUNT(*) as cnt FROM portfolio_holdings").fetchone()
        if row["cnt"] == 0:
            _seed_holdings(conn)
    finally:
        conn.close()


def _seed_holdings(conn: sqlite3.Connection):
    """Seed portfolio_holdings from config.yaml."""
    if not os.path.exists(CONFIG_PATH):
        logger.warning("config.yaml not found at %s, skipping seed", CONFIG_PATH)
        return

    with open(CONFIG_PATH, "r") as f:
        config = yaml.safe_load(f)

    holdings = config.get("portfolio", {}).get("holdings", [])
    if not holdings:
        return

    now = datetime.utcnow().isoformat()
    for h in holdings:
        ticker = h.get("ticker", h.get("name", "UNKNOWN").replace(" ", "_").upper())
        conn.execute(
            """INSERT OR IGNORE INTO portfolio_holdings
               (ticker, name, shares, value_eur, allocation_pct, type,
                currency, sectors, notes, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ticker,
                h.get("name", ticker),
                h.get("shares"),
                h.get("value_eur", 0),
                h.get("allocation_pct"),
                h.get("type", "other"),
                "EUR",
                h.get("sectors"),
                h.get("notes"),
                now,
            ),
        )
    conn.commit()
    logger.info("Seeded %d holdings from config.yaml", len(holdings))


def insert_indicator(source: str, code: str, name: str, value: float,
                     unit: str | None, date: str, fetched_at: str):
    conn = get_connection()
    try:
        conn.execute(
            """INSERT OR IGNORE INTO indicators
               (source, indicator_code, indicator_name, value, unit, date, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (source, code, name, value, unit, date, fetched_at),
        )
        conn.commit()
    finally:
        conn.close()


def insert_indicators_batch(rows: list[tuple]):
    conn = get_connection()
    try:
        conn.executemany(
            """INSERT OR IGNORE INTO indicators
               (source, indicator_code, indicator_name, value, unit, date, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        conn.commit()
    finally:
        conn.close()


def get_indicator_history(code: str, limit: int = 365,
                          as_of_date: str | None = None) -> list[dict]:
    conn = get_connection()
    try:
        if as_of_date:
            rows = conn.execute(
                """SELECT * FROM indicators
                   WHERE indicator_code = ? AND date <= ?
                   ORDER BY date DESC LIMIT ?""",
                (code, as_of_date, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM indicators
                   WHERE indicator_code = ?
                   ORDER BY date DESC LIMIT ?""",
                (code, limit),
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_latest_indicator(code: str) -> dict | None:
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT * FROM indicators
               WHERE indicator_code = ?
               ORDER BY date DESC LIMIT 1""",
            (code,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_indicators_since(since_date: str) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM indicators
               WHERE fetched_at >= ?
               ORDER BY indicator_code, date DESC""",
            (since_date,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def insert_filing(ticker: str, filing_type: str, filed_date: str,
                  period_of_report: str | None, accession_number: str,
                  url: str, raw_text: str | None, fetched_at: str) -> bool:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT OR IGNORE INTO filings
               (ticker, filing_type, filed_date, period_of_report,
                accession_number, url, raw_text, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (ticker, filing_type, filed_date, period_of_report,
             accession_number, url, raw_text, fetched_at),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def update_filing_analysis(accession_number: str, analysis: str):
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE filings SET analysis = ? WHERE accession_number = ?",
            (analysis, accession_number),
        )
        conn.commit()
    finally:
        conn.close()


def filing_exists(accession_number: str) -> bool:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT 1 FROM filings WHERE accession_number = ?",
            (accession_number,),
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def get_filings_since(since_date: str, ticker: str = "AMZN") -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM filings
               WHERE ticker = ? AND fetched_at >= ?
               ORDER BY filed_date DESC""",
            (ticker, since_date),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def insert_policy_event(source: str, title: str, url: str,
                        published_date: str, raw_text: str | None,
                        fetched_at: str) -> bool:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT OR IGNORE INTO policy_events
               (source, title, url, published_date, raw_text, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (source, title, url, published_date, raw_text, fetched_at),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def update_policy_analysis(url: str, analysis: str, relevance_score: float):
    conn = get_connection()
    try:
        conn.execute(
            """UPDATE policy_events
               SET analysis = ?, relevance_score = ?
               WHERE url = ?""",
            (analysis, relevance_score, url),
        )
        conn.commit()
    finally:
        conn.close()


def policy_event_exists(url: str) -> bool:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT 1 FROM policy_events WHERE url = ?", (url,)
        ).fetchone()
        return row is not None
    finally:
        conn.close()


def get_policy_events_since(since_date: str, min_relevance: float = 0.0) -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM policy_events
               WHERE fetched_at >= ? AND (relevance_score IS NULL OR relevance_score >= ?)
               ORDER BY published_date DESC""",
            (since_date, min_relevance),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def insert_digest(digest_date: str, digest_type: str, content: str) -> int:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO digests (digest_date, digest_type, content)
               VALUES (?, ?, ?)""",
            (digest_date, digest_type, content),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def mark_digest_sent(digest_id: int, sent_at: str):
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE digests SET sent_at = ? WHERE id = ?",
            (sent_at, digest_id),
        )
        conn.commit()
    finally:
        conn.close()


def insert_alert(alert_type: str, severity: str, title: str, body: str,
                 portfolio_impact: str | None, created_at: str) -> int:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO alerts
               (alert_type, severity, title, body, portfolio_impact, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (alert_type, severity, title, body, portfolio_impact, created_at),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def mark_alert_sent(alert_id: int, sent_at: str):
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE alerts SET sent_at = ? WHERE id = ?",
            (sent_at, alert_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_unsent_alerts() -> list[dict]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM alerts WHERE sent_at IS NULL ORDER BY created_at"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_last_successful_fetch() -> str | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT MAX(fetched_at) as last_fetch FROM indicators"
        ).fetchone()
        return row["last_fetch"] if row else None
    finally:
        conn.close()


# ----- Backtest predictions CRUD -----

def insert_backtest_prediction(as_of_date: str, run_at: str,
                                signal_context: str, recommendation_text: str,
                                confidence: str | None) -> int:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO backtest_predictions
               (as_of_date, run_at, signal_context, recommendation_text, confidence)
               VALUES (?, ?, ?, ?, ?)""",
            (as_of_date, run_at, signal_context, recommendation_text, confidence),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_pending_backtest_evaluations(min_age_days: int = 90) -> list[dict]:
    """Return backtest predictions with no outcome yet, old enough to evaluate."""
    conn = get_connection()
    try:
        cutoff = (datetime.utcnow() - timedelta(days=min_age_days)).strftime("%Y-%m-%d")
        rows = conn.execute(
            """SELECT * FROM backtest_predictions
               WHERE outcome_note IS NULL AND as_of_date <= ?
               ORDER BY as_of_date""",
            (cutoff,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def update_backtest_outcome(prediction_id: int, outcome_note: str,
                             outcome_correct: int, evaluated_at: str):
    conn = get_connection()
    try:
        conn.execute(
            """UPDATE backtest_predictions
               SET outcome_note = ?, outcome_correct = ?, outcome_evaluated_at = ?
               WHERE id = ?""",
            (outcome_note, outcome_correct, evaluated_at, prediction_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_evaluated_backtests(limit: int = 20) -> list[dict]:
    """Return evaluated backtest predictions, newest first."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM backtest_predictions
               WHERE outcome_note IS NOT NULL
               ORDER BY as_of_date DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_all_backtest_predictions() -> list[dict]:
    """Return all backtest predictions for reporting."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM backtest_predictions ORDER BY as_of_date DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


# ----- Portfolio holdings CRUD -----

def upsert_holdings(holdings: list[dict]):
    """Replace portfolio holdings. Each dict must have at least: ticker, name, value_eur, type."""
    conn = get_connection()
    try:
        now = datetime.utcnow().isoformat()
        conn.execute("DELETE FROM portfolio_holdings")
        for h in holdings:
            conn.execute(
                """INSERT INTO portfolio_holdings
                   (ticker, name, shares, value_eur, allocation_pct, type,
                    currency, sectors, notes, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    h["ticker"],
                    h["name"],
                    h.get("shares"),
                    h["value_eur"],
                    h.get("allocation_pct"),
                    h["type"],
                    h.get("currency", "EUR"),
                    h.get("sectors"),
                    h.get("notes"),
                    now,
                ),
            )
        conn.commit()
        logger.info("Upserted %d portfolio holdings", len(holdings))
    finally:
        conn.close()


def get_all_holdings() -> list[dict]:
    """Return all portfolio holdings."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM portfolio_holdings ORDER BY value_eur DESC"
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_total_portfolio_value() -> float:
    """Return sum of all holdings' value_eur."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT COALESCE(SUM(value_eur), 0) as total FROM portfolio_holdings"
        ).fetchone()
        return row["total"]
    finally:
        conn.close()


def clear_holdings():
    """Delete all portfolio holdings."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM portfolio_holdings")
        conn.commit()
        logger.info("Cleared all portfolio holdings")
    finally:
        conn.close()


# ----- Recommendations CRUD -----

def insert_recommendation(signal_type: str, signal_key: str, signal_data: str | None,
                          recommendation_text: str, confidence: str | None,
                          created_at: str) -> int:
    conn = get_connection()
    try:
        cursor = conn.execute(
            """INSERT INTO recommendations
               (signal_type, signal_key, signal_data, recommendation_text,
                confidence, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (signal_type, signal_key, signal_data, recommendation_text,
             confidence, created_at),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def mark_recommendation_sent(rec_id: int, sent_at: str):
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE recommendations SET sent_at = ? WHERE id = ?",
            (sent_at, rec_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_recent_recommendations(signal_key: str, hours: int = 24) -> list[dict]:
    """Return recommendations for the given signal_key created within the last N hours."""
    conn = get_connection()
    try:
        cutoff = (datetime.utcnow() - timedelta(hours=hours)).isoformat()
        rows = conn.execute(
            """SELECT * FROM recommendations
               WHERE signal_key = ? AND created_at >= ?
               ORDER BY created_at DESC""",
            (signal_key, cutoff),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def upsert_tracked_ticker(ticker: str, name: str | None = None,
                          currency: str | None = None,
                          source: str = "recommendation") -> bool:
    """Register a ticker in the tracking table. Returns True if newly inserted."""
    conn = get_connection()
    try:
        now = datetime.utcnow().isoformat()
        cursor = conn.execute(
            """INSERT INTO tracked_tickers (ticker, name, currency, source, first_seen, last_seen)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(ticker) DO UPDATE SET last_seen=excluded.last_seen, active=1""",
            (ticker, name or ticker, currency, source, now, now),
        )
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def get_tracked_tickers(active_only: bool = True) -> list[dict]:
    """Return all tickers registered in the tracking table."""
    conn = get_connection()
    try:
        query = "SELECT * FROM tracked_tickers"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY first_seen"
        rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_last_recommendations(limit: int = 5) -> list[dict]:
    """Return the most recent N recommendations across all signal types."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """SELECT * FROM recommendations
               ORDER BY created_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_recommendations_for_retrospective(min_age_days: int = 7,
                                          max_age_days: int = 28) -> list[dict]:
    """Return sent recommendations between min_age_days and max_age_days old."""
    conn = get_connection()
    try:
        now = datetime.utcnow()
        cutoff_old = (now - timedelta(days=max_age_days)).isoformat()
        cutoff_recent = (now - timedelta(days=min_age_days)).isoformat()
        rows = conn.execute(
            """SELECT * FROM recommendations
               WHERE sent_at IS NOT NULL
               AND created_at >= ? AND created_at < ?
               ORDER BY created_at DESC""",
            (cutoff_old, cutoff_recent),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_any_recommendation_since(cutoff_iso: str) -> dict | None:
    """Return the most recent recommendation created after cutoff_iso, across all signal types."""
    conn = get_connection()
    try:
        row = conn.execute(
            """SELECT * FROM recommendations
               WHERE created_at >= ?
               ORDER BY created_at DESC LIMIT 1""",
            (cutoff_iso,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_portfolio_state() -> dict | None:
    """Return the most recent portfolio state (fingerprint + last recommendation summary)."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM portfolio_state ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def save_portfolio_state(macro_fingerprint: str, recommendation_summary: str):
    """Persist portfolio state after a recommendation is sent."""
    conn = get_connection()
    try:
        now = datetime.utcnow().isoformat()
        conn.execute(
            """INSERT INTO portfolio_state (macro_fingerprint, recommendation_summary, created_at)
               VALUES (?, ?, ?)""",
            (macro_fingerprint, recommendation_summary, now),
        )
        conn.commit()
    finally:
        conn.close()
