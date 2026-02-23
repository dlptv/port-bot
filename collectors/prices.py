"""
Yahoo Finance price data via yfinance library.
Track portfolio holdings + benchmark indices.
"""

import logging
from datetime import datetime, timedelta

import yfinance as yf
import pandas as pd

from storage.db import insert_indicators_batch

logger = logging.getLogger(__name__)

TICKERS = {
    "AMZN": {"name": "Amazon", "currency": "USD"},
    "VWCE.DE": {"name": "Vanguard All-World ETF", "currency": "EUR"},
    "4GLD.DE": {"name": "Xetra-Gold", "currency": "EUR"},
    "^GSPC": {"name": "S&P 500", "currency": "USD", "benchmark": True},
    "^STOXX50E": {"name": "Euro Stoxx 50", "currency": "EUR", "benchmark": True},
    "EURUSD=X": {"name": "EUR/USD", "currency": None, "fx": True},
}


class PricesCollector:
    def fetch_ticker(self, ticker: str, period: str = "1y") -> dict | None:
        """Fetch price history for a single ticker. Returns summary + stores history."""
        meta = TICKERS.get(ticker, {"name": ticker})
        try:
            t = yf.Ticker(ticker)
            hist = t.history(period=period)

            if hist.empty:
                logger.warning("No price data for %s", ticker)
                return None

            now = datetime.utcnow().isoformat()
            rows = []
            for date_idx, row in hist.iterrows():
                date_str = date_idx.strftime("%Y-%m-%d")
                rows.append((
                    "yahoo", f"PRICE_{ticker}", meta["name"],
                    float(row["Close"]), meta.get("currency"),
                    date_str, now,
                ))

            if rows:
                insert_indicators_batch(rows)

            # Compute summary stats
            closes = hist["Close"]
            current = float(closes.iloc[-1])
            high_52w = float(closes.max())
            low_52w = float(closes.min())

            # Moving averages
            ma_50 = float(closes.tail(50).mean()) if len(closes) >= 50 else None
            ma_200 = float(closes.tail(200).mean()) if len(closes) >= 200 else None

            # Weekly change
            if len(closes) >= 6:
                week_ago = float(closes.iloc[-6])
                weekly_change_pct = round((current - week_ago) / week_ago * 100, 2)
            else:
                weekly_change_pct = None

            # Distance from 52w high
            distance_from_high_pct = round((current - high_52w) / high_52w * 100, 2)

            # Golden/death cross
            cross = None
            if ma_50 is not None and ma_200 is not None:
                if ma_50 > ma_200:
                    cross = "golden_cross"
                else:
                    cross = "death_cross"

            return {
                "ticker": ticker,
                "name": meta["name"],
                "currency": meta.get("currency"),
                "current_price": round(current, 2),
                "week_change_pct": weekly_change_pct,
                "high_52w": round(high_52w, 2),
                "low_52w": round(low_52w, 2),
                "distance_from_high_pct": distance_from_high_pct,
                "ma_50": round(ma_50, 2) if ma_50 else None,
                "ma_200": round(ma_200, 2) if ma_200 else None,
                "cross_signal": cross,
                "last_date": hist.index[-1].strftime("%Y-%m-%d"),
            }

        except Exception as e:
            logger.error("Failed to fetch %s: %s", ticker, e)
            return None

    def fetch_all(self) -> dict[str, dict]:
        """Fetch all tickers. Returns dict keyed by ticker symbol."""
        results = {}
        for ticker in TICKERS:
            data = self.fetch_ticker(ticker)
            if data:
                results[ticker] = data
        return results

    def check_fx_shock(self, threshold_pct: float = 2.0) -> dict | None:
        """Check if EUR/USD moved more than threshold in last 24 hours."""
        try:
            t = yf.Ticker("EURUSD=X")
            hist = t.history(period="5d")
            if len(hist) < 2:
                return None

            current = float(hist["Close"].iloc[-1])
            yesterday = float(hist["Close"].iloc[-2])
            change_pct = abs((current - yesterday) / yesterday * 100)

            if change_pct >= threshold_pct:
                return {
                    "pair": "EUR/USD",
                    "current": round(current, 4),
                    "previous": round(yesterday, 4),
                    "change_pct": round(change_pct, 2),
                    "direction": "EUR strengthening" if current > yesterday else "EUR weakening",
                }
            return None
        except Exception as e:
            logger.error("FX shock check failed: %s", e)
            return None
