"""
SEC EDGAR API for AMZN filings.
AMZN CIK: 0001018724
"""

import time
import logging
from datetime import datetime, timedelta

import requests

from storage.db import insert_filing, filing_exists
from utils.scraper import scrape

logger = logging.getLogger(__name__)

AMZN_CIK = "0001018724"
SUBMISSIONS_URL = f"https://data.sec.gov/submissions/CIK{AMZN_CIK}.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data/1018724"
MAX_RETRIES = 3
RETRY_BACKOFF = 2

HEADERS = {
    "User-Agent": "PortfolioAgent/1.0 (contact@email.com)",
    "Accept": "application/json",
}

TRACKED_TYPES = {"10-Q", "10-K", "8-K", "4"}


class EDGARCollector:
    def _request(self, url: str) -> dict | None:
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=30)
                if resp.status_code == 429:
                    wait = RETRY_BACKOFF ** (attempt + 1)
                    logger.warning("EDGAR rate limited, waiting %ds", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                wait = RETRY_BACKOFF ** (attempt + 1)
                logger.warning("EDGAR request failed (attempt %d): %s", attempt + 1, e)
                if attempt < MAX_RETRIES - 1:
                    time.sleep(wait)
        return None

    def _request_text(self, url: str) -> str | None:
        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=60)
                if resp.status_code == 429:
                    time.sleep(RETRY_BACKOFF ** (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as e:
                logger.warning("EDGAR text request failed (attempt %d): %s", attempt + 1, e)
                if attempt < MAX_RETRIES - 1:
                    time.sleep(RETRY_BACKOFF ** (attempt + 1))
        return None

    def fetch_latest_filings(self, ticker: str = "AMZN",
                             filing_types: list[str] | None = None) -> list[dict]:
        """Fetch latest filings from EDGAR submissions endpoint."""
        if filing_types is None:
            filing_types = list(TRACKED_TYPES)

        data = self._request(SUBMISSIONS_URL)
        if not data:
            logger.error("Failed to fetch EDGAR submissions")
            return []

        recent = data.get("filings", {}).get("recent", {})
        if not recent:
            logger.warning("No recent filings found")
            return []

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])
        primary_docs = recent.get("primaryDocument", [])
        periods = recent.get("reportDate", [])

        filings = []
        for i in range(len(forms)):
            form_type = forms[i]
            # Map "4" to match tracked type "4"
            if form_type not in filing_types:
                continue

            accession = accessions[i]
            accession_path = accession.replace("-", "")
            doc = primary_docs[i] if i < len(primary_docs) else ""
            url = f"{ARCHIVES_BASE}/{accession_path}/{doc}" if doc else ""

            filings.append({
                "ticker": ticker,
                "filing_type": form_type,
                "filed_date": dates[i] if i < len(dates) else "",
                "period_of_report": periods[i] if i < len(periods) else None,
                "accession_number": accession,
                "url": url,
            })

        # SEC rate limit: max 10 req/sec
        time.sleep(0.2)
        return filings

    def is_new_filing(self, accession_number: str) -> bool:
        return not filing_exists(accession_number)

    def download_filing_text(self, url: str, filing_type: str = "") -> str | None:
        """Download and extract text from a filing URL.

        10-K and 10-Q use a larger limit (200k chars) so the filing agent
        has enough document to navigate. 8-K and Form 4 are naturally short
        and stay at the 80k cap.
        """
        if not url:
            return None

        # 10-K/10-Q are large; give the agentic analyzer more to work with.
        char_limit = 200000 if filing_type in ("10-K", "10-Q") else 80000

        # Try Firecrawl first (handles complex HTML well), then raw request
        text = scrape(url)
        if text:
            if len(text) > char_limit:
                mid = char_limit // 2
                text = text[:mid] + "\n\n[... TRUNCATED ...]\n\n" + text[-mid:]
            return text

        # Fallback: raw HTML fetch
        raw = self._request_text(url)
        if raw:
            from html.parser import HTMLParser
            from io import StringIO

            class HTMLStripper(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.result = StringIO()
                    self.skip = False

                def handle_starttag(self, tag, attrs):
                    if tag in ("script", "style"):
                        self.skip = True

                def handle_endtag(self, tag):
                    if tag in ("script", "style"):
                        self.skip = False

                def handle_data(self, data):
                    if not self.skip:
                        self.result.write(data)

            stripper = HTMLStripper()
            stripper.feed(raw)
            text = stripper.result.getvalue()

            if len(text) > char_limit:
                mid = char_limit // 2
                text = text[:mid] + "\n\n[... TRUNCATED ...]\n\n" + text[-mid:]
            return text

        return None

    def process_new_filings(self, max_age_days: int = 7) -> list[dict]:
        """Fetch filings, download text for new ones, store in DB. Returns new filings.

        On first run, older filings are recorded in the DB (so they won't be
        processed again) but only filings from the last max_age_days are
        actually downloaded, analyzed, and returned for alerting.
        """
        filings = self.fetch_latest_filings()
        new_filings = []
        now = datetime.utcnow()
        cutoff = (now - timedelta(days=max_age_days)).strftime("%Y-%m-%d")
        now_str = now.isoformat()

        for filing in filings:
            if not self.is_new_filing(filing["accession_number"]):
                continue

            filed_date = filing.get("filed_date", "")

            # Old filing: record in DB to avoid future reprocessing, but
            # don't download text, analyze, or create alerts.
            if filed_date < cutoff:
                insert_filing(
                    ticker=filing["ticker"],
                    filing_type=filing["filing_type"],
                    filed_date=filed_date,
                    period_of_report=filing.get("period_of_report"),
                    accession_number=filing["accession_number"],
                    url=filing["url"],
                    raw_text=None,
                    fetched_at=now_str,
                )
                continue

            logger.info("New filing: %s %s (%s)",
                        filing["ticker"], filing["filing_type"], filed_date)

            raw_text = self.download_filing_text(filing["url"], filing["filing_type"])
            time.sleep(1)  # SEC rate limit

            inserted = insert_filing(
                ticker=filing["ticker"],
                filing_type=filing["filing_type"],
                filed_date=filed_date,
                period_of_report=filing.get("period_of_report"),
                accession_number=filing["accession_number"],
                url=filing["url"],
                raw_text=raw_text,
                fetched_at=now_str,
            )

            if inserted:
                filing["raw_text"] = raw_text
                new_filings.append(filing)

        return new_filings
