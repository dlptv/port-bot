"""
Central bank minutes collector — FOMC and ECB Governing Council.
Requires scraping complex HTML pages via Firecrawl.
"""

import logging
from datetime import datetime

import requests

from storage.db import insert_policy_event, policy_event_exists
from utils.scraper import scrape

logger = logging.getLogger(__name__)

FOMC_CALENDAR_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_MINUTES_BASE = "https://www.federalreserve.gov/monetarypolicy/fomcminutes"
ECB_ACCOUNTS_URL = "https://www.ecb.europa.eu/press/accounts/html/index.en.html"

HEADERS = {
    "User-Agent": "PortfolioAgent/1.0 (contact@email.com)",
}


class CentralBankCollector:
    def _find_fomc_minutes_links(self) -> list[dict]:
        """Scrape FOMC calendar page to find minutes links."""
        text = scrape(FOMC_CALENDAR_URL)
        if not text:
            logger.error("Failed to scrape FOMC calendar")
            return []

        # Parse the markdown/text for minutes links
        # FOMC minutes URLs follow pattern: /monetarypolicy/fomcminutes20260129.htm
        import re
        links = []
        for match in re.finditer(
            r'(https?://www\.federalreserve\.gov/monetarypolicy/fomcminutes\d{8}\.htm)',
            text
        ):
            url = match.group(1)
            # Extract date from URL
            date_str = re.search(r'fomcminutes(\d{8})', url)
            if date_str:
                d = date_str.group(1)
                formatted = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
                links.append({
                    "url": url,
                    "date": formatted,
                    "source": "fomc",
                    "title": f"FOMC Minutes — {formatted}",
                })

        # Also try relative links
        for match in re.finditer(r'/monetarypolicy/fomcminutes(\d{8})\.htm', text):
            d = match.group(1)
            url = f"https://www.federalreserve.gov/monetarypolicy/fomcminutes{d}.htm"
            formatted = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
            if not any(l["url"] == url for l in links):
                links.append({
                    "url": url,
                    "date": formatted,
                    "source": "fomc",
                    "title": f"FOMC Minutes — {formatted}",
                })

        return links

    def _find_ecb_accounts_links(self) -> list[dict]:
        """Scrape ECB accounts index page for latest meeting accounts."""
        text = scrape(ECB_ACCOUNTS_URL)
        if not text:
            logger.error("Failed to scrape ECB accounts page")
            return []

        import re
        links = []
        # ECB account URLs vary but typically contain /press/accounts/
        for match in re.finditer(
            r'(https?://www\.ecb\.europa\.eu/press/accounts/\d{4}/html/[^\s"<>]+)',
            text
        ):
            url = match.group(1)
            links.append({
                "url": url,
                "source": "ecb",
                "title": f"ECB Monetary Policy Account",
                "date": None,
            })

        # Also try relative links
        for match in re.finditer(
            r'(/press/accounts/\d{4}/html/[^\s"<>]+\.en\.html)',
            text
        ):
            url = f"https://www.ecb.europa.eu{match.group(1)}"
            if not any(l["url"] == url for l in links):
                links.append({
                    "url": url,
                    "source": "ecb",
                    "title": "ECB Monetary Policy Account",
                    "date": None,
                })

        return links

    def check_fomc_minutes(self) -> list[dict]:
        """Check for new FOMC minutes. Returns list of new documents."""
        links = self._find_fomc_minutes_links()
        new_docs = []
        now = datetime.utcnow().isoformat()

        for link in links[:5]:  # only check most recent 5
            if policy_event_exists(link["url"]):
                continue

            logger.info("New FOMC minutes: %s", link["title"])
            full_text = scrape(link["url"])

            inserted = insert_policy_event(
                source="fomc",
                title=link["title"],
                url=link["url"],
                published_date=link["date"] or now,
                raw_text=full_text[:80000] if full_text else None,
                fetched_at=now,
            )

            if inserted:
                link["raw_text"] = full_text
                new_docs.append(link)

        return new_docs

    def check_ecb_accounts(self) -> list[dict]:
        """Check for new ECB monetary policy accounts."""
        links = self._find_ecb_accounts_links()
        new_docs = []
        now = datetime.utcnow().isoformat()

        for link in links[:5]:
            if policy_event_exists(link["url"]):
                continue

            logger.info("New ECB account: %s", link["url"])
            full_text = scrape(link["url"])

            inserted = insert_policy_event(
                source="ecb",
                title=link["title"],
                url=link["url"],
                published_date=link.get("date") or now,
                raw_text=full_text[:80000] if full_text else None,
                fetched_at=now,
            )

            if inserted:
                link["raw_text"] = full_text
                new_docs.append(link)

        return new_docs

    def check_all(self) -> list[dict]:
        """Check both FOMC and ECB for new minutes/accounts."""
        new_docs = []
        new_docs.extend(self.check_fomc_minutes())
        new_docs.extend(self.check_ecb_accounts())
        return new_docs
