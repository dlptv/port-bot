"""
Historical data backfill — populates the DB with 5+ years of data.

Covers the regime episodes needed for a diverse RLHF loop:
  2020: COVID crash → V-shaped recovery (recession → expansion)
  2021: Post-COVID boom, near-zero rates (expansion)
  2022: Inflation spike, rate hike cycle (late cycle → stress)
  2023: SVB banking crisis, soft-landing attempt (stress → caution)
  2024: Disinflation, soft landing, AI boom (expansion → late cycle)
  2025: Stagflation, tariff shock, Iran war (stress / stagflation)

Uses INSERT OR IGNORE throughout — safe to re-run, no duplicates.
"""

import logging
import os
import time
from datetime import datetime

import requests
import yfinance as yf
import pandas as pd

from collectors.fred import INDICATORS as FRED_INDICATORS
from collectors.ecb import ECB_INDICATORS, ECBCollector
from analysis.regime_universe import REGIME_INSTRUMENTS
from storage.db import insert_indicators_batch

logger = logging.getLogger(__name__)

BACKFILL_START = "2019-01-01"

# ---------------------------------------------------------------------------
# All tickers to backfill with full price history
# ---------------------------------------------------------------------------

# Portfolio + benchmarks already tracked by PricesCollector
_PORTFOLIO_TICKERS = {
    "VWCE.DE": ("Vanguard FTSE All-World UCITS ETF", "EUR"),
    "AMZN":    ("Amazon.com Inc",                     "USD"),
    "4GLD.DE": ("Euwax Gold II",                      "EUR"),
    "PPFB.DE": ("Xetra Physical Gold",                "EUR"),
    "EUNA.DE": ("iShares Core EUR Govt Bond ETF",      "EUR"),
    "^GSPC":   ("S&P 500",                             "USD"),
    "^STOXX50E":("Euro Stoxx 50",                     "EUR"),
    "EURUSD=X":("EUR/USD",                             None),
}

# Every unique ticker across the full regime universe (all phases)
_REGIME_TICKERS: dict[str, tuple[str, str | None]] = {}
for instruments in REGIME_INSTRUMENTS.values():
    for ticker, name, _ in instruments:
        if ticker not in _REGIME_TICKERS:
            _REGIME_TICKERS[ticker] = (name, "USD")  # most are USD-listed

# Override EUR-listed instruments
for t in ("PPFB.DE", "EUNA.DE", "4GLD.DE", "VWCE.DE", "EWJ"):
    if t in _REGIME_TICKERS:
        _REGIME_TICKERS[t] = (_REGIME_TICKERS[t][0], "EUR")

ALL_PRICE_TICKERS: dict[str, tuple[str, str | None]] = {
    **_PORTFOLIO_TICKERS,
    **{t: v for t, v in _REGIME_TICKERS.items() if t not in _PORTFOLIO_TICKERS},
}


# ---------------------------------------------------------------------------
# FRED backfill
# ---------------------------------------------------------------------------

def backfill_fred(start_date: str = BACKFILL_START) -> int:
    """Fetch full FRED history for all tracked indicators from start_date.
    Returns total observations stored."""
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise ValueError("FRED_API_KEY not set")

    base_url = "https://api.stlouisfed.org/fred/series/observations"
    total = 0
    now = datetime.utcnow().isoformat()

    for code, meta in FRED_INDICATORS.items():
        try:
            resp = requests.get(base_url, params={
                "series_id": code,
                "api_key": api_key,
                "file_type": "json",
                "sort_order": "asc",
                "observation_start": start_date,
                "limit": 10000,
            }, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error("FRED backfill failed for %s: %s", code, e)
            time.sleep(1)
            continue

        rows = []
        for obs in data.get("observations", []):
            if obs["value"] == ".":
                continue
            try:
                value = float(obs["value"])
            except ValueError:
                continue

            v_min = meta.get("value_min")
            v_max = meta.get("value_max")
            if (v_min is not None and value < v_min) or \
               (v_max is not None and value > v_max):
                continue

            rows.append((
                "fred", code, meta["name"],
                value, meta.get("unit"), obs["date"], now,
            ))

        if rows:
            insert_indicators_batch(rows)
            logger.info("FRED backfill %s: %d observations", code, len(rows))
            total += len(rows)

        time.sleep(0.3)  # FRED rate limit

    return total


# ---------------------------------------------------------------------------
# ECB backfill
# ---------------------------------------------------------------------------

def backfill_ecb(start_date: str = BACKFILL_START) -> int:
    """Fetch full ECB history for all tracked indicators from start_date."""
    ecb_base = "https://data-api.ecb.europa.eu/service/data"
    total = 0
    now = datetime.utcnow().isoformat()
    ecb = ECBCollector()

    # Convert YYYY-MM-DD → YYYY-MM for ECB period format
    start_period = start_date[:7]

    for code, meta in ECB_INDICATORS.items():
        flow = meta.get("flow", code.split(".")[0])
        key = code[len(flow) + 1:]

        try:
            resp = requests.get(
                f"{ecb_base}/{flow}/{key}",
                params={
                    "format": "jsondata",
                    "detail": "dataonly",
                    "startPeriod": start_period,
                },
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error("ECB backfill failed for %s: %s", code, e)
            time.sleep(1)
            continue

        observations = ecb._parse_ecb_json(data, code)
        rows = []
        for obs in observations:
            if obs["value"] is None:
                continue
            date_str = obs["date"]
            if len(date_str) == 7:
                date_str = f"{date_str}-01"
            rows.append((
                "ecb", code, meta["name"],
                obs["value"], meta.get("unit"), date_str, now,
            ))

        if rows:
            insert_indicators_batch(rows)
            logger.info("ECB backfill %s: %d observations", code, len(rows))
            total += len(rows)

        time.sleep(1)

    return total


# ---------------------------------------------------------------------------
# Price backfill (yfinance)
# ---------------------------------------------------------------------------

def backfill_prices(start_date: str = BACKFILL_START) -> int:
    """Fetch full price history for all portfolio + regime universe tickers.
    Returns total observations stored."""
    total = 0
    now = datetime.utcnow().isoformat()
    tickers = list(ALL_PRICE_TICKERS.keys())

    logger.info(
        "Backfilling prices for %d tickers from %s", len(tickers), start_date
    )

    # Download in batches of 10 to avoid yfinance timeout
    batch_size = 10
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i: i + batch_size]
        try:
            raw = yf.download(
                batch,
                start=start_date,
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            logger.error("yfinance batch download failed: %s", e)
            time.sleep(2)
            continue

        if raw.empty:
            continue

        # yf.download with multiple tickers returns MultiIndex columns
        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw["Close"]
        else:
            # Single ticker — wrap in DataFrame
            close_df = raw[["Close"]].rename(columns={"Close": batch[0]})

        rows = []
        for ticker in batch:
            if ticker not in close_df.columns:
                continue
            name, currency = ALL_PRICE_TICKERS.get(ticker, (ticker, "USD"))
            series = close_df[ticker].dropna()
            for date_idx, price in series.items():
                date_str = date_idx.strftime("%Y-%m-%d")
                rows.append((
                    "yahoo", f"PRICE_{ticker}", name,
                    float(price), currency,
                    date_str, now,
                ))

        if rows:
            insert_indicators_batch(rows)
            batch_count = sum(
                1 for r in rows
                if True  # count all rows
            )
            logger.info(
                "Price backfill batch [%s]: %d observations",
                ", ".join(batch), len(rows),
            )
            total += len(rows)

        time.sleep(0.5)

    return total


# ---------------------------------------------------------------------------
# Master backfill runner
# ---------------------------------------------------------------------------

def run_full_backfill(start_date: str = BACKFILL_START) -> dict[str, int]:
    """Run all three backfills. Returns counts per source."""
    logger.info("=== BACKFILL START (from %s) ===", start_date)

    logger.info("--- FRED backfill ---")
    fred_count = backfill_fred(start_date)

    logger.info("--- ECB backfill ---")
    ecb_count = backfill_ecb(start_date)

    logger.info("--- Price backfill ---")
    price_count = backfill_prices(start_date)

    summary = {
        "fred": fred_count,
        "ecb": ecb_count,
        "prices": price_count,
        "total": fred_count + ecb_count + price_count,
    }
    logger.info(
        "=== BACKFILL COMPLETE: FRED=%d ECB=%d prices=%d total=%d ===",
        fred_count, ecb_count, price_count, summary["total"],
    )
    return summary
