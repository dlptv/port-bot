"""
Per-ticker enrichment: price technicals + recent news/analyst snippets.

Called transparently inside _generate_and_send() before every Claude call.
Fetches price data (DB-cached if fresh) and news snippets for single_stock
and commodity holdings, then returns a formatted block for prompt injection.
"""

import logging
from datetime import datetime, timedelta

from storage.db import get_indicator_history
from collectors.prices import PricesCollector
from utils.scraper import search

logger = logging.getLogger(__name__)

# Holdings types that benefit from per-ticker enrichment
ENRICHABLE_TYPES = {"single_stock", "commodity"}

# Skip live price fetch if DB data is within this many hours
PRICE_CACHE_HOURS = 6


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _currency_sym(currency: str | None) -> str:
    if currency == "USD":
        return "$"
    if currency == "EUR":
        return "€"
    return ""


def _is_cache_fresh(ticker: str) -> bool:
    """Return True if DB has price data fetched within PRICE_CACHE_HOURS."""
    rows = get_indicator_history(f"PRICE_{ticker}", limit=2)
    if not rows:
        return False
    fetched_at_str = rows[0].get("fetched_at", "")
    if not fetched_at_str:
        return False
    try:
        fetched_at = datetime.fromisoformat(fetched_at_str)
        age_hours = (datetime.utcnow() - fetched_at).total_seconds() / 3600
        return age_hours <= PRICE_CACHE_HOURS
    except ValueError:
        return False


def _build_summary_from_db(ticker: str, as_of_date: str | None = None) -> dict | None:
    """Compute price summary stats from stored DB rows (avoids live fetch).

    as_of_date: if set, only use price data on or before that date.
    """
    rows = get_indicator_history(f"PRICE_{ticker}", limit=252, as_of_date=as_of_date)
    if not rows:
        return None

    # rows are sorted DESC by date
    values = [r["value"] for r in rows]
    current = values[0]
    currency = rows[0].get("unit")  # stored as unit field in indicators table
    name = rows[0].get("indicator_name", ticker)

    high_52w = max(values)
    low_52w = min(values)
    distance_from_high_pct = round((current - high_52w) / high_52w * 100, 2)

    # Approximate 5 trading days for weekly change
    week_change_pct = None
    if len(values) >= 6:
        week_change_pct = round((current - values[5]) / values[5] * 100, 2)

    ma_50 = round(sum(values[:50]) / 50, 2) if len(values) >= 50 else None
    ma_200 = round(sum(values[:200]) / 200, 2) if len(values) >= 200 else None

    cross = None
    if ma_50 is not None and ma_200 is not None:
        cross = "golden_cross" if ma_50 > ma_200 else "death_cross"

    return {
        "ticker": ticker,
        "name": name,
        "currency": currency,
        "current_price": round(current, 2),
        "week_change_pct": week_change_pct,
        "high_52w": round(high_52w, 2),
        "low_52w": round(low_52w, 2),
        "distance_from_high_pct": distance_from_high_pct,
        "ma_50": ma_50,
        "ma_200": ma_200,
        "cross_signal": cross,
        "last_date": rows[0]["date"],
    }


def _fetch_price_live(ticker: str) -> dict | None:
    """Fetch live price data via yfinance (also writes to DB)."""
    try:
        return PricesCollector().fetch_ticker(ticker)
    except Exception as e:
        logger.warning("Live price fetch failed for %s: %s", ticker, e)
        return None


def _get_price_data(ticker: str) -> dict | None:
    """Return price summary dict. Uses DB cache if fresh, else fetches live."""
    if _is_cache_fresh(ticker):
        data = _build_summary_from_db(ticker)
        if data:
            return data
    # Either stale or DB build failed — fetch live (also updates DB)
    return _fetch_price_live(ticker)


def _compute_momentum(ticker: str, as_of_date: str | None = None) -> dict:
    """Compute 1-month and 3-month returns from DB price history."""
    rows = get_indicator_history(f"PRICE_{ticker}", limit=90, as_of_date=as_of_date)
    if len(rows) < 2:
        return {}

    latest = rows[0]["value"]

    one_month_return = None
    if len(rows) >= 22:
        one_month_return = round((latest - rows[21]["value"]) / rows[21]["value"] * 100, 1)

    three_month_return = None
    if len(rows) >= 63:
        three_month_return = round((latest - rows[62]["value"]) / rows[62]["value"] * 100, 1)
    elif len(rows) >= 2:
        # Use all available history if less than 3 months
        three_month_return = round((latest - rows[-1]["value"]) / rows[-1]["value"] * 100, 1)

    return {
        "one_month_return": one_month_return,
        "three_month_return": three_month_return,
    }


def _fetch_news_snippets(ticker: str, ticker_name: str) -> list[dict]:
    """Run 2 search queries and collect up to 2 snippets each (4 total, deduplicated)."""
    queries = [
        f'"{ticker_name}" stock analyst forecast 2026',
        f'"{ticker_name}" earnings news outlook',
    ]
    seen_urls: set[str] = set()
    snippets = []

    for query in queries:
        try:
            results = search(query, limit=5)
            count = 0
            for r in results:
                url = r.get("url", "")
                if url in seen_urls:
                    continue
                text = (r.get("snippet") or r.get("title") or "").strip()
                if not text:
                    continue
                seen_urls.add(url)
                snippets.append({
                    "snippet": text[:200],
                    "date": r.get("published_date", ""),
                    "url": url,
                })
                count += 1
                if count >= 2:
                    break
        except Exception as e:
            logger.warning("News search failed for %s ('%s'): %s", ticker, query, e)

    return snippets


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def _format_ticker_block(ticker: str, price_data: dict,
                         momentum: dict, snippets: list[dict]) -> str:
    """Format one ticker's enrichment data into a readable text block."""
    cur = _currency_sym(price_data.get("currency"))
    lines = []

    # Header: price + weekly change + MAs + cross signal
    header_parts = []

    if price_data.get("current_price") is not None:
        header_parts.append(f"{cur}{price_data['current_price']:.2f}")

    if price_data.get("week_change_pct") is not None:
        wc = price_data["week_change_pct"]
        header_parts.append(f"{'+' if wc >= 0 else ''}{wc:.1f}% WoW")

    ma_parts = []
    if price_data.get("ma_50") is not None:
        ma_parts.append(f"MA50 {cur}{price_data['ma_50']:.0f}")
    if price_data.get("ma_200") is not None:
        ma_parts.append(f"MA200 {cur}{price_data['ma_200']:.0f}")
    if ma_parts:
        cross = price_data.get("cross_signal", "")
        cross_str = " (golden cross)" if cross == "golden_cross" else " (death cross)" if cross == "death_cross" else ""
        header_parts.append(" / ".join(ma_parts) + cross_str)

    lines.append(f"{ticker} — " + " | ".join(header_parts))

    # Stats line: 52w range + distance from high + momentum
    stats_parts = []

    if price_data.get("low_52w") is not None and price_data.get("high_52w") is not None:
        stats_parts.append(f"52w: {cur}{price_data['low_52w']:.0f}–{cur}{price_data['high_52w']:.0f}")

    if price_data.get("distance_from_high_pct") is not None:
        dfh = price_data["distance_from_high_pct"]
        stats_parts.append(f"Now {dfh:+.0f}% from high")

    if momentum.get("one_month_return") is not None:
        m1 = momentum["one_month_return"]
        stats_parts.append(f"1m: {'+' if m1 >= 0 else ''}{m1:.1f}%")

    if momentum.get("three_month_return") is not None:
        m3 = momentum["three_month_return"]
        stats_parts.append(f"3m: {'+' if m3 >= 0 else ''}{m3:.1f}%")

    if stats_parts:
        lines.append("  " + " | ".join(stats_parts))

    # News/analyst snippets
    if snippets:
        lines.append("  Recent analyst/news snippets:")
        for s in snippets:
            date_str = f" ({s['date'][:10]})" if s.get("date") else ""
            lines.append(f'  • "{s["snippet"]}..."{date_str}')

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_ticker_context(holdings: list[dict],
                         as_of_date: str | None = None) -> str:
    """
    For each significant holding (single_stock, commodity), fetch:
    1. Price technicals (from DB cache or live Yahoo Finance)
    2. Recent news + analyst snippets (2 search queries)

    as_of_date: if set, uses only DB-stored prices up to that date and skips
    live fetch and news search (which would reflect current data, not historical).

    Returns a formatted text block for injection into the Claude prompt,
    or an empty string if no enrichable holdings or all fetches fail.
    """
    enrichable = [h for h in holdings if h.get("type") in ENRICHABLE_TYPES]
    if not enrichable:
        return ""

    blocks = []
    for holding in enrichable:
        ticker = holding["ticker"]
        ticker_name = holding.get("name", ticker)
        try:
            if as_of_date:
                # Historical mode: DB only, no live fetch, no news (avoids look-ahead)
                price_data = _build_summary_from_db(ticker, as_of_date=as_of_date)
                snippets = []
            else:
                price_data = _get_price_data(ticker)
                snippets = _fetch_news_snippets(ticker, ticker_name)

            if not price_data:
                logger.warning("No price data for %s — skipping ticker enrichment", ticker)
                continue

            momentum = _compute_momentum(ticker, as_of_date=as_of_date)
            block = _format_ticker_block(ticker, price_data, momentum, snippets)
            if block:
                blocks.append(block)

        except Exception as e:
            logger.warning("Ticker enrichment failed for %s: %s", ticker, e)

    if not blocks:
        return ""

    return "TICKER CONTEXT:\n\n" + "\n\n".join(blocks)


def build_candidate_context(candidates: list[dict]) -> str:
    """
    For each watchlist candidate, fetch price technicals and news snippets.
    Returns formatted blocks for injection into the Claude prompt (no section header —
    caller adds it), or "" if candidates is empty or all enrichments fail.
    """
    if not candidates:
        return ""

    blocks = []
    for candidate in candidates:
        ticker = candidate["ticker"]
        ticker_name = candidate.get("name", ticker)
        rationale = candidate.get("rationale", "")
        try:
            price_data = _get_price_data(ticker)
            if not price_data:
                logger.warning("No price data for candidate %s — skipping", ticker)
                continue

            momentum = _compute_momentum(ticker)
            snippets = _fetch_news_snippets(ticker, ticker_name)
            block = _format_ticker_block(ticker, price_data, momentum, snippets)
            if not block:
                continue
            if rationale:
                block += f"\n  Rationale: {rationale}"
            blocks.append(block)

        except Exception as e:
            logger.warning("Candidate enrichment failed for %s: %s", ticker, e)

    return "\n\n".join(blocks)
