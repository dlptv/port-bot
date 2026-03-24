"""
Firecrawl abstraction layer.
Falls back to requests + BeautifulSoup if Firecrawl is unavailable.
Also provides a search() function via Firecrawl /v1/search or SearXNG directly.
"""

import os
import logging
import requests

logger = logging.getLogger(__name__)

FIRECRAWL_URL = os.getenv("FIRECRAWL_URL", "http://localhost:3002")
SEARXNG_URL = os.getenv("SEARXNG_URL", "http://localhost:8080")
REQUEST_TIMEOUT = 60


def _firecrawl_available() -> bool:
    try:
        resp = requests.get(f"{FIRECRAWL_URL}/", timeout=5)
        return resp.status_code < 500
    except Exception:
        return False


def _scrape_firecrawl(url: str) -> str | None:
    try:
        resp = requests.post(
            f"{FIRECRAWL_URL}/v1/scrape",
            json={"url": url, "formats": ["markdown"]},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("success"):
            return data.get("data", {}).get("markdown", "")
        logger.warning("Firecrawl returned success=false for %s: %s", url, data)
        return None
    except Exception as e:
        logger.warning("Firecrawl failed for %s: %s", url, e)
        return None


def _scrape_bs4(url: str) -> str | None:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        logger.error("BeautifulSoup not installed. Run: pip install beautifulsoup4 lxml")
        return None

    try:
        headers = {
            "User-Agent": "PortfolioAgent/1.0 (contact@email.com)",
            "Accept": "text/html,application/xhtml+xml",
        }
        resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")

        # Remove script, style, nav elements
        for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        # Collapse multiple blank lines
        lines = [line for line in text.splitlines() if line.strip()]
        return "\n".join(lines)
    except Exception as e:
        logger.warning("BS4 scrape failed for %s: %s", url, e)
        return None


_use_firecrawl: bool | None = None


def scrape(url: str) -> str | None:
    """Scrape a URL and return clean text. Tries Firecrawl first, falls back to BS4."""
    global _use_firecrawl

    if _use_firecrawl is None:
        _use_firecrawl = _firecrawl_available()
        if _use_firecrawl:
            logger.info("Firecrawl available at %s", FIRECRAWL_URL)
        else:
            logger.info("Firecrawl unavailable, using BeautifulSoup fallback")

    if _use_firecrawl:
        result = _scrape_firecrawl(url)
        if result is not None:
            return result
        logger.info("Firecrawl failed, falling back to BS4 for %s", url)

    return _scrape_bs4(url)


# ---------------------------------------------------------------------------
# Search — Firecrawl /v1/search → SearXNG direct fallback
# ---------------------------------------------------------------------------

def _search_firecrawl(query: str, limit: int = 10) -> list[dict]:
    """Use Firecrawl's /v1/search endpoint (backed by SearXNG)."""
    try:
        resp = requests.post(
            f"{FIRECRAWL_URL}/v1/search",
            json={"query": query, "limit": limit, "scrapeOptions": {"formats": []}},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("success"):
            return data.get("data", [])
        return []
    except Exception as e:
        logger.debug("Firecrawl search failed for '%s': %s", query, e)
        return []


def _search_searxng(query: str, limit: int = 10, time_range: str = "day") -> list[dict]:
    """Query SearXNG directly and return normalised result dicts."""
    try:
        params = {
            "q": query,
            "format": "json",
            "categories": "news,general",
        }
        if time_range:
            params["time_range"] = time_range  # day, week, month, year
        resp = requests.get(
            f"{SEARXNG_URL}/search",
            params=params,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        raw = resp.json().get("results", [])
        results = []
        for r in raw[:limit]:
            results.append({
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "snippet": r.get("content", ""),
                "published_date": r.get("publishedDate") or r.get("pub_date", ""),
                "source": r.get("engine", "searxng"),
            })
        return results
    except Exception as e:
        logger.warning("SearXNG search failed for '%s': %s", query, e)
        return []


def search(query: str, limit: int = 10, time_range: str = "day") -> list[dict]:
    """
    Search the web for the given query. Tries Firecrawl /v1/search first
    (which internally uses SearXNG), then falls back to SearXNG directly.

    Returns list of dicts with keys: url, title, snippet, published_date, source.
    """
    global _use_firecrawl
    if _use_firecrawl is None:
        _use_firecrawl = _firecrawl_available()

    if _use_firecrawl:
        results = _search_firecrawl(query, limit=limit)
        if results:
            # Normalise Firecrawl result format
            normalised = []
            for r in results:
                normalised.append({
                    "url": r.get("url", ""),
                    "title": r.get("title", ""),
                    "snippet": r.get("description", r.get("markdown", ""))[:500],
                    "published_date": r.get("publishedDate", ""),
                    "source": "firecrawl",
                })
            return normalised

    # Direct SearXNG fallback
    return _search_searxng(query, limit=limit, time_range=time_range)
