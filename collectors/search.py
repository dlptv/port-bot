"""
Web search collector using SearXNG (via Firecrawl or directly).

Searches for recent financial/macro news relevant to the portfolio.
Returns results as policy-event-like dicts for analysis.
"""

import logging
from datetime import datetime, timezone

from storage.db import policy_event_exists, insert_policy_event

logger = logging.getLogger(__name__)

# Search queries scoped to portfolio holdings and macro themes.
# Each entry: (query_string, source_label, search_time_range)
SEARCH_QUERIES_6H = [
    ("Federal Reserve FOMC interest rates monetary policy decision", "web-search", "day"),
    ("Amazon AMZN earnings AWS cloud revenue stock news", "web-search", "day"),
    ("US inflation CPI PCE data release", "web-search", "day"),
    ("stock market recession risk S&P 500 correction", "web-search", "day"),
    ("gold price safe haven COMEX", "web-search", "day"),
]

SEARCH_QUERIES_24H = [
    ("ECB European Central Bank interest rate decision Lagarde", "web-search", "week"),
    ("gold silver price outlook COMEX positioning", "web-search", "week"),
    ("US tariffs trade policy impact stocks Europe", "web-search", "week"),
    ("VWCE global equity ETF outlook MSCI All World", "web-search", "week"),
    ("yield curve inversion recession Sahm rule indicator", "web-search", "week"),
    ("ifo ZEW Germany economic sentiment business climate", "web-search", "week"),
    ("NVIDIA AI data center earnings outlook", "web-search", "week"),
    ("US recession probability leading indicators", "web-search", "week"),
]


def fetch_news(queries: list[tuple[str, str, str]], max_per_query: int = 5) -> list[dict]:
    """
    Run search queries and return new policy-event-like dicts (not yet in DB).

    Each returned dict has: source, title, url, published_date, raw_text, fetched_at.
    """
    from utils.scraper import search  # local import to avoid circular deps

    now = datetime.now(timezone.utc).isoformat()
    new_events = []

    for query, source_label, time_range in queries:
        try:
            results = search(query, limit=max_per_query, time_range=time_range)
        except Exception as e:
            logger.warning("Search failed for '%s': %s", query, e)
            continue

        for r in results:
            url = r.get("url", "")
            if not url:
                continue

            # Skip if already in DB
            if policy_event_exists(url):
                continue

            title = r.get("title", url)
            snippet = r.get("snippet", "")
            published_date = r.get("published_date") or now[:10]

            # Store in DB (raw_text = snippet for now; full text fetched by policy collector)
            inserted = insert_policy_event(
                source=source_label,
                title=title,
                url=url,
                published_date=published_date,
                raw_text=snippet or None,
                fetched_at=now,
            )

            if inserted:
                new_events.append({
                    "source": source_label,
                    "title": title,
                    "url": url,
                    "published_date": published_date,
                    "raw_text": snippet,
                })
                logger.info("New search result: %s", title[:80])

    logger.info("Search collector: %d new events from %d queries", len(new_events), len(queries))
    return new_events


def fetch_6h_news() -> list[dict]:
    """Run short-horizon queries (same-day news). Called from task_6h."""
    return fetch_news(SEARCH_QUERIES_6H)


def fetch_24h_news() -> list[dict]:
    """Run broader queries (weekly horizon). Called from task_24h."""
    return fetch_news(SEARCH_QUERIES_24H)
