"""
FRED API collector for US macro indicators.
API docs: https://fred.stlouisfed.org/docs/api/fred/
"""

import os
import time
import logging
from datetime import datetime, timedelta

import requests

from storage.db import insert_indicators_batch, get_indicator_history

logger = logging.getLogger(__name__)

FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"
MAX_RETRIES = 3
RETRY_BACKOFF = 2  # seconds, exponential

INDICATORS = {
    "T10Y2Y": {
        "name": "10Y-2Y Treasury Spread",
        "unit": "percent",
        "alert_below": 0.10,
        "alert_above": None,
        "context": (
            "Inverted yield curve preceded 7/9 recessions since 1970. "
            "Impacts: all equity positions face drawdown risk."
        ),
    },
    "T10YFF": {
        "name": "10Y Treasury minus Fed Funds Rate",
        "unit": "percent",
        "alert_below": 0.0,
        "alert_above": None,
        "context": "Near-term forward spread. Inversion signals Fed is too tight.",
    },
    "UNRATE": {
        "name": "US Unemployment Rate",
        "unit": "percent",
        "alert_below": None,
        "alert_above": 4.5,
        "context": (
            "Rising unemployment historically precedes equity drawdowns. "
            "Sahm Rule: recession likely if 3mo avg rises 0.5pp above 12mo low."
        ),
    },
    "ICSA": {
        "name": "Initial Jobless Claims (Weekly)",
        "unit": "thousands",
        "alert_below": None,
        "alert_above": 300000,
        "context": "Weekly leading indicator. Sustained above 300k = labor market weakening.",
    },
    "CPIAUCSL": {
        "name": "CPI All Urban Consumers (Monthly, SA)",
        "unit": "index",
        "alert_below": None,
        "alert_above": None,
        "context": "Headline inflation. Rising CPI = Fed hawkish = equity headwind.",
    },
    "PCEPILFE": {
        "name": "Core PCE Price Index (Fed preferred measure)",
        "unit": "index",
        "alert_below": None,
        "alert_above": None,
        "context": "Fed's preferred inflation gauge. Above 3% YoY = rate hike risk.",
    },
    "UMCSENT": {
        "name": "UMich Consumer Sentiment",
        "unit": "index",
        "alert_below": 65,
        "alert_above": None,
        "context": "Consumer confidence. Below 65 = recession-level pessimism.",
    },
    "MICH": {
        "name": "UMich 1Y Inflation Expectations",
        "unit": "percent",
        "alert_below": None,
        "alert_above": 4.0,
        "context": (
            "Consumer inflation expectations (1-year ahead). "
            "Above 4% signals unanchored expectations, hawkish Fed risk."
        ),
    },
    "VIXCLS": {
        "name": "CBOE VIX (Fear Index)",
        "unit": "index",
        "alert_below": None,
        "alert_above": 25,
        "context": (
            "VIX > 25 = market stress. VIX > 35 = panic. "
            "Pause new equity deployment during elevated VIX."
        ),
    },
    "FEDFUNDS": {
        "name": "Federal Funds Effective Rate",
        "unit": "percent",
        "alert_below": None,
        "alert_above": None,
        "context": "Fed policy rate. Direction matters more than level.",
    },
    "DTWEXBGS": {
        "name": "US Dollar Index (Trade Weighted, Broad)",
        "unit": "index",
        "alert_below": None,
        "alert_above": None,
        "context": (
            "Strong USD = headwind for non-US earnings in All-World ETF. "
            "Weak USD = tailwind for EUR-based investor holding USD assets."
        ),
    },
    "BAMLH0A0HYM2": {
        "name": "ICE BofA US High Yield Spread",
        "unit": "percent",
        "alert_below": None,
        "alert_above": 5.0,
        "context": (
            "High yield spread widening = credit market stress = risk-off. "
            "Above 5% historically precedes equity corrections."
        ),
    },
    "M2SL": {
        "name": "M2 Money Supply",
        "unit": "billions_usd",
        "alert_below": None,
        "alert_above": None,
        "context": "Money supply growth/contraction. Declining M2 = liquidity tightening.",
    },
}


class FREDCollector:
    def __init__(self):
        self.api_key = os.getenv("FRED_API_KEY")
        if not self.api_key:
            raise ValueError("FRED_API_KEY not set in environment")

    def _request(self, params: dict) -> dict | None:
        params["api_key"] = self.api_key
        params["file_type"] = "json"

        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(FRED_BASE, params=params, timeout=30)
                if resp.status_code == 429:
                    wait = RETRY_BACKOFF ** (attempt + 1)
                    logger.warning("FRED rate limited, waiting %ds", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                wait = RETRY_BACKOFF ** (attempt + 1)
                logger.warning("FRED request failed (attempt %d): %s", attempt + 1, e)
                if attempt < MAX_RETRIES - 1:
                    time.sleep(wait)
        return None

    def fetch_indicator(self, indicator_code: str) -> list[dict]:
        """Fetch latest + 12mo history for a single indicator."""
        start_date = (datetime.utcnow() - timedelta(days=400)).strftime("%Y-%m-%d")
        meta = INDICATORS.get(indicator_code, {})

        data = self._request({
            "series_id": indicator_code,
            "sort_order": "desc",
            "limit": 365,
            "observation_start": start_date,
        })

        if not data or "observations" not in data:
            logger.error("No data for FRED indicator %s", indicator_code)
            return []

        now = datetime.utcnow().isoformat()
        results = []
        rows = []

        for obs in data["observations"]:
            if obs["value"] == ".":
                continue
            value = float(obs["value"])
            entry = {
                "source": "fred",
                "indicator_code": indicator_code,
                "indicator_name": meta.get("name", indicator_code),
                "value": value,
                "unit": meta.get("unit"),
                "date": obs["date"],
            }
            results.append(entry)
            rows.append((
                "fred", indicator_code, meta.get("name", indicator_code),
                value, meta.get("unit"), obs["date"], now,
            ))

        if rows:
            insert_indicators_batch(rows)
            logger.info("Stored %d observations for %s", len(rows), indicator_code)

        return results

    def fetch_all(self) -> dict[str, list[dict]]:
        """Fetch all indicators, returns dict keyed by indicator code."""
        results = {}
        for code in INDICATORS:
            results[code] = self.fetch_indicator(code)
            time.sleep(0.5)  # respect rate limits
        return results

    def check_thresholds(self) -> list[dict]:
        """Compare latest values against alert thresholds."""
        breaches = []
        for code, meta in INDICATORS.items():
            history = get_indicator_history(code, limit=1)
            if not history:
                continue

            latest = history[0]
            value = latest["value"]
            breached = False
            threshold_type = None
            threshold_value = None

            if meta.get("alert_below") is not None and value < meta["alert_below"]:
                breached = True
                threshold_type = "below"
                threshold_value = meta["alert_below"]
            elif meta.get("alert_above") is not None and value > meta["alert_above"]:
                breached = True
                threshold_type = "above"
                threshold_value = meta["alert_above"]

            # Check if within 20% of threshold (WATCH zone)
            near_threshold = False
            if not breached:
                if meta.get("alert_below") is not None:
                    distance = value - meta["alert_below"]
                    range_size = abs(meta["alert_below"]) * 0.2 if meta["alert_below"] != 0 else 0.2
                    if distance < range_size:
                        near_threshold = True
                        threshold_type = "approaching_below"
                        threshold_value = meta["alert_below"]
                if meta.get("alert_above") is not None:
                    distance = meta["alert_above"] - value
                    range_size = abs(meta["alert_above"]) * 0.2
                    if distance < range_size:
                        near_threshold = True
                        threshold_type = "approaching_above"
                        threshold_value = meta["alert_above"]

            if breached or near_threshold:
                breaches.append({
                    "code": code,
                    "name": meta["name"],
                    "latest_value": value,
                    "latest_date": latest["date"],
                    "threshold_breached": breached,
                    "near_threshold": near_threshold,
                    "threshold_type": threshold_type,
                    "threshold_value": threshold_value,
                    "alert_severity": "warning" if breached else "watch",
                    "context": meta["context"],
                })

        return breaches

    def compute_trends(self) -> dict[str, dict]:
        """Compute 3mo/6mo/12mo trends for each indicator."""
        trends = {}
        now = datetime.utcnow()
        cutoffs = {
            "3m": (now - timedelta(days=90)).strftime("%Y-%m-%d"),
            "6m": (now - timedelta(days=180)).strftime("%Y-%m-%d"),
            "12m": (now - timedelta(days=365)).strftime("%Y-%m-%d"),
        }

        for code, meta in INDICATORS.items():
            history = get_indicator_history(code, limit=365)
            if not history:
                continue

            latest_value = history[0]["value"]
            latest_date = history[0]["date"]

            trend = {
                "code": code,
                "name": meta["name"],
                "latest_value": latest_value,
                "latest_date": latest_date,
                "unit": meta.get("unit"),
                "context": meta["context"],
            }

            for period, cutoff in cutoffs.items():
                past_values = [h["value"] for h in history if h["date"] <= cutoff]
                if past_values:
                    past_avg = sum(past_values[:5]) / len(past_values[:5])
                    trend[f"trend_{period}"] = round(latest_value - past_avg, 4)
                else:
                    trend[f"trend_{period}"] = None

            # Direction: compare latest to 3-month trend
            if trend.get("trend_3m") is not None:
                if trend["trend_3m"] > 0.01:
                    trend["direction"] = "rising"
                elif trend["trend_3m"] < -0.01:
                    trend["direction"] = "declining"
                else:
                    trend["direction"] = "flat"
            else:
                trend["direction"] = "unknown"

            # Acceleration: compare 3m trend to 6m trend
            if trend.get("trend_3m") is not None and trend.get("trend_6m") is not None:
                t3 = abs(trend["trend_3m"])
                t6 = abs(trend["trend_6m"])
                if t6 == 0:
                    trend["acceleration"] = "stable"
                elif t3 > t6:
                    trend["acceleration"] = "accelerating"
                elif t3 < t6:
                    trend["acceleration"] = "decelerating"
                else:
                    trend["acceleration"] = "stable"
            else:
                trend["acceleration"] = "unknown"

            trends[code] = trend

        return trends
