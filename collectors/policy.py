"""
RSS feed monitoring for policy events.
Primary sources: executive orders, legislation, regulations.
"""

import logging
from datetime import datetime

import feedparser

from storage.db import insert_policy_event, policy_event_exists
from utils.scraper import scrape

logger = logging.getLogger(__name__)

RSS_FEEDS = {
    "whitehouse_presidential_actions": {
        "url": "https://www.whitehouse.gov/presidential-actions/feed/",
        "source": "whitehouse",
        "context": (
            "Executive orders, proclamations, memoranda. "
            "Direct policy action — tariffs, sanctions, fiscal."
        ),
    },
    "whitehouse_briefing": {
        "url": "https://www.whitehouse.gov/briefing-room/feed/",
        "source": "whitehouse",
        "context": "Official statements, press briefings.",
    },
    "federal_register_significant": {
        "url": (
            "https://www.federalregister.gov/documents/search.atom?"
            "conditions%5Bsignificant%5D=1&conditions%5Btype%5D=PRESDOCU"
        ),
        "source": "fed_register",
        "context": "Significant presidential documents. Regulatory impact.",
    },
    "congress_legislation": {
        "url": "https://www.congress.gov/rss/presented-to-president.xml",
        "source": "congress",
        "context": "Bills presented to president for signature. Final legislative stage.",
    },
    "ecb_press_releases": {
        "url": "https://www.ecb.europa.eu/rss/press.html",
        "source": "ecb",
        "context": "ECB monetary policy decisions, press conferences.",
    },
    "federalreserve_monetary": {
        "url": "https://www.federalreserve.gov/feeds/press_monetary.xml",
        "source": "federal_reserve",
        "context": (
            "Federal Reserve monetary policy press releases: FOMC rate decisions, "
            "forward guidance, quantitative easing/tightening announcements. "
            "Highest-impact source for equity and bond positioning."
        ),
    },
    "federalreserve_all": {
        "url": "https://www.federalreserve.gov/feeds/press_all.xml",
        "source": "federal_reserve",
        "context": (
            "All Federal Reserve press releases: includes bank supervision, "
            "financial stability reports, stress test results, and regulatory actions."
        ),
    },
}


class PolicyCollector:
    def fetch_feed(self, feed_key: str) -> list[dict]:
        """Parse a single RSS feed and return new entries."""
        feed_config = RSS_FEEDS.get(feed_key)
        if not feed_config:
            logger.error("Unknown feed: %s", feed_key)
            return []

        try:
            feed = feedparser.parse(feed_config["url"])
        except Exception as e:
            logger.error("Failed to parse feed %s: %s", feed_key, e)
            return []

        if feed.bozo and not feed.entries:
            logger.warning("Feed %s returned error: %s", feed_key, feed.bozo_exception)
            return []

        new_entries = []
        now = datetime.utcnow().isoformat()

        for entry in feed.entries:
            url = entry.get("link", "")
            if not url or policy_event_exists(url):
                continue

            # Parse date
            published = entry.get("published_parsed") or entry.get("updated_parsed")
            if published:
                pub_date = datetime(*published[:6]).isoformat()
            else:
                pub_date = now

            title = entry.get("title", "Untitled")

            inserted = insert_policy_event(
                source=feed_config["source"],
                title=title,
                url=url,
                published_date=pub_date,
                raw_text=None,
                fetched_at=now,
            )

            if inserted:
                new_entries.append({
                    "source": feed_config["source"],
                    "title": title,
                    "url": url,
                    "published_date": pub_date,
                    "feed_context": feed_config["context"],
                })

        logger.info("Feed %s: %d new entries", feed_key, len(new_entries))
        return new_entries

    def fetch_all_feeds(self) -> list[dict]:
        """Parse all RSS feeds. Returns list of new entries."""
        all_new = []
        for feed_key in RSS_FEEDS:
            new_entries = self.fetch_feed(feed_key)
            all_new.extend(new_entries)
        return all_new

    def fetch_full_text(self, url: str) -> str | None:
        """Scrape full text of a policy event page."""
        text = scrape(url)
        if text and len(text) > 80000:
            text = text[:80000]
        return text
