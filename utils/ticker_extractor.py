"""
Auto-discovery of ticker symbols from recommendation text.

Scans free text for ticker-like tokens, validates them against yfinance,
and registers new ones in the tracked_tickers DB table so PricesCollector
picks them up on the next run.

Design: conservative by default. A token must pass three gates:
  1. Pattern match (2–6 uppercase alphanumeric, optional .XX exchange suffix)
  2. Not in the blocklist (macro codes, common English words, prose tokens)
  3. yfinance returns price history (confirms it's a real tradeable ticker)
"""

import logging
import re

import yfinance as yf

from storage.db import upsert_tracked_ticker, get_tracked_tickers, get_indicator_history

logger = logging.getLogger(__name__)

# Ticker-like pattern: 2–6 uppercase alphanumeric + optional exchange suffix
_PATTERN = re.compile(r'\b([A-Z][A-Z0-9]{1,5}(?:\.[A-Z]{2,3})?)\b')

# Tokens that look like tickers but aren't — macro codes, common words, prose
_BLOCKLIST = frozenset({
    # FRED / ECB macro series codes
    "T10Y2Y", "T10YFF", "UNRATE", "ICSA", "FEDFUNDS", "CPIAUCSL", "PCEPILFE",
    "UMCSENT", "MICH", "VIXCLS", "DTWEXBGS", "BAMLH0A0HYM2", "M2SL",
    "NFCI", "SAHMREALTIME", "RECPROUSM156N",
    # Financial abbreviations
    "AWS", "GDP", "CPI", "PCE", "VIX", "YOY", "QOQ", "FCF", "ROI", "DCA",
    "TLH", "FBA", "DXY", "FX", "USD", "EUR", "ECB", "FED", "FOMC",
    "MA50", "MA200", "HICP", "PDF",
    # Common English words / recommendation prose
    "ETF", "CEO", "CFO", "COT", "WAR", "NOW", "NET", "ALL", "FOR", "BUT",
    "AND", "THE", "WITH", "FROM", "INTO", "THIS", "THAT", "WHAT", "NOT",
    "NEW", "KEY", "TWO", "ONE", "HIGH", "LOW", "BASE", "BULL", "BEAR",
    "BUY", "SELL", "HOLD", "BONDS", "CASH", "TRADE", "AREAS", "ADDS",
    "MIXED", "MACRO", "MAJOR", "CROSS", "WATCH", "IMPACT", "IMPORT",
    "REVIEW", "REGIME", "RULING", "COURT", "COVID", "METALS", "AMAZON",
    "TARIFF", "SIGNAL", "PRIOR", "RISK", "RATE", "RATES", "ACTION",
    "NOTE", "MEDIUM", "ABOVE", "BELOW", "SINCE", "STILL", "OPEN",
    "WEEK", "MONTH", "YEAR",
})


def _already_have_prices(ticker: str) -> bool:
    """Return True if we already store price history for this ticker."""
    return bool(get_indicator_history(f"PRICE_{ticker}", limit=1))


def _validate_yfinance(ticker: str) -> bool:
    """Return True if yfinance can return price data for this ticker."""
    try:
        hist = yf.Ticker(ticker).history(period="5d")
        return not hist.empty
    except Exception:
        return False


def extract_and_register(text: str, source: str = "recommendation") -> list[str]:
    """Scan text for ticker symbols, validate, and register new ones.

    Returns list of newly registered ticker strings.
    Only registered tickers are returned; already-known ones are silently skipped.
    yfinance validation is only called for genuinely unknown candidates to minimise
    API calls.
    """
    # Build set of already-known tickers (tracked_tickers table + existing price data)
    known = {row["ticker"] for row in get_tracked_tickers(active_only=False)}

    candidates: set[str] = set()
    for m in _PATTERN.finditer(text):
        token = m.group(1)
        if token in _BLOCKLIST:
            continue
        if token in known:
            continue
        if _already_have_prices(token):
            known.add(token)
            continue
        # Skip purely numeric-looking tokens like "200B", "10K"
        if re.match(r'^\d+[A-Z]{0,2}$', token):
            continue
        candidates.add(token)

    newly_registered: list[str] = []
    for ticker in sorted(candidates):
        if _validate_yfinance(ticker):
            upsert_tracked_ticker(ticker, name=ticker, source=source)
            newly_registered.append(ticker)
            logger.info("Auto-discovered ticker '%s' from %s — added to tracking", ticker, source)
        else:
            logger.debug("Rejected candidate '%s' — not found in yfinance", ticker)

    return newly_registered
