"""AMZN earnings calendar — detects upcoming earnings dates via yfinance."""
import logging
from datetime import datetime
import yfinance as yf

logger = logging.getLogger(__name__)
EARNINGS_TICKERS = ["AMZN"]


def get_next_earnings(ticker: str) -> dict | None:
    """Return {ticker, earnings_date, days_away} or None."""
    try:
        cal = yf.Ticker(ticker).calendar
        if cal is None:
            return None
        earnings_date = cal.get("Earnings Date")
        if earnings_date is None:
            return None
        if isinstance(earnings_date, list):
            earnings_date = earnings_date[0]
        if hasattr(earnings_date, "to_pydatetime"):
            earnings_date = earnings_date.to_pydatetime()
        if hasattr(earnings_date, "tzinfo") and earnings_date.tzinfo:
            earnings_date = earnings_date.replace(tzinfo=None)
        if not isinstance(earnings_date, datetime):
            earnings_date = datetime.fromisoformat(str(earnings_date)[:10])
        today = datetime.utcnow().replace(tzinfo=None)
        days_away = (earnings_date.date() - today.date()).days
        return {"ticker": ticker, "earnings_date": earnings_date, "days_away": days_away}
    except Exception as e:
        logger.warning("Could not fetch earnings date for %s: %s", ticker, e)
        return None


def check_upcoming_earnings(lookahead_days: int = 5) -> list[dict]:
    """Return earnings events within lookahead_days for tracked tickers."""
    upcoming = []
    for ticker in EARNINGS_TICKERS:
        result = get_next_earnings(ticker)
        if result and 0 <= result["days_away"] <= lookahead_days:
            upcoming.append(result)
    return upcoming
