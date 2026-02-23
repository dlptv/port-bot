"""
ECB Statistical Data Warehouse API collector.
Base URL: https://data-api.ecb.europa.eu/service/data/
"""

import os
import time
import logging
from datetime import datetime, timedelta

import requests

from storage.db import insert_indicators_batch, get_indicator_history

logger = logging.getLogger(__name__)

ECB_BASE = "https://data-api.ecb.europa.eu/service/data"
MAX_RETRIES = 3
RETRY_BACKOFF = 2

ECB_INDICATORS = {
    "FM.M.U2.EUR.4F.MM.EURIBOR3MD_.HSTA": {
        "name": "3-Month Euribor",
        "unit": "percent",
        "alert_below": None,
        "alert_above": None,
        "context": "EU interbank lending rate. Rising = ECB tightening.",
        "flow": "FM",
    },
    "ICP.M.U2.N.000000.4.ANR": {
        "name": "EU HICP Inflation YoY",
        "unit": "percent",
        "alert_below": None,
        "alert_above": 3.0,
        "context": (
            "EU headline inflation. ECB target is 2%. Above 3% = rate hike risk. "
            "Impacts EUR-denominated cash position and bond yields."
        ),
        "flow": "ICP",
    },
    "EXR.D.USD.EUR.SP00.A": {
        "name": "EUR/USD Exchange Rate",
        "unit": "rate",
        "alert_below": None,
        "alert_above": None,
        "context": (
            "Weakening EUR = your AMZN position gains in EUR terms. "
            "Strengthening EUR = AMZN loses in EUR terms."
        ),
        "flow": "EXR",
    },
}


class ECBCollector:
    def _request(self, flow: str, key: str, params: dict | None = None) -> dict | None:
        url = f"{ECB_BASE}/{flow}/{key}"
        default_params = {"format": "jsondata", "detail": "dataonly"}
        if params:
            default_params.update(params)

        for attempt in range(MAX_RETRIES):
            try:
                resp = requests.get(url, params=default_params, timeout=30)
                if resp.status_code == 429:
                    wait = RETRY_BACKOFF ** (attempt + 1)
                    logger.warning("ECB rate limited, waiting %ds", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                wait = RETRY_BACKOFF ** (attempt + 1)
                logger.warning("ECB request failed (attempt %d): %s", attempt + 1, e)
                if attempt < MAX_RETRIES - 1:
                    time.sleep(wait)
        return None

    def _parse_ecb_json(self, data: dict, indicator_code: str) -> list[dict]:
        """Parse ECB SDMX JSON data format into flat observations."""
        results = []
        try:
            datasets = data.get("dataSets", [])
            if not datasets:
                return results

            structure = data.get("structure", {})
            dimensions = structure.get("dimensions", {})
            obs_dims = dimensions.get("observation", [])

            # Find the time dimension
            time_values = []
            for dim in obs_dims:
                if dim.get("id") == "TIME_PERIOD":
                    time_values = [v["id"] for v in dim.get("values", [])]
                    break

            # Get observations from first series
            series = datasets[0].get("series", {})
            if not series:
                # Try observation-level data
                observations = datasets[0].get("observations", {})
                for idx_str, obs_data in observations.items():
                    idx = int(idx_str)
                    if idx < len(time_values) and obs_data:
                        results.append({
                            "date": time_values[idx],
                            "value": obs_data[0],
                        })
            else:
                # Series-level data
                for series_key, series_data in series.items():
                    observations = series_data.get("observations", {})
                    for idx_str, obs_data in observations.items():
                        idx = int(idx_str)
                        if idx < len(time_values) and obs_data:
                            results.append({
                                "date": time_values[idx],
                                "value": obs_data[0],
                            })

        except (KeyError, IndexError, TypeError) as e:
            logger.error("Failed to parse ECB data for %s: %s", indicator_code, e)

        return results

    def fetch_indicator(self, indicator_code: str) -> list[dict]:
        """Fetch latest + 12mo history for a single ECB indicator."""
        meta = ECB_INDICATORS.get(indicator_code, {})
        flow = meta.get("flow", indicator_code.split(".")[0])

        # Extract the key part (everything after flow.)
        key = indicator_code[len(flow) + 1:]

        data = self._request(flow, key, {"lastNObservations": "60"})
        if not data:
            logger.error("No data for ECB indicator %s", indicator_code)
            return []

        observations = self._parse_ecb_json(data, indicator_code)
        if not observations:
            logger.warning("No observations parsed for %s", indicator_code)
            return []

        now = datetime.utcnow().isoformat()
        results = []
        rows = []

        for obs in observations:
            if obs["value"] is None:
                continue
            # Normalize date: ECB may return YYYY-MM or YYYY-MM-DD
            date_str = obs["date"]
            if len(date_str) == 7:  # YYYY-MM
                date_str = f"{date_str}-01"

            entry = {
                "source": "ecb",
                "indicator_code": indicator_code,
                "indicator_name": meta.get("name", indicator_code),
                "value": obs["value"],
                "unit": meta.get("unit"),
                "date": date_str,
            }
            results.append(entry)
            rows.append((
                "ecb", indicator_code, meta.get("name", indicator_code),
                obs["value"], meta.get("unit"), date_str, now,
            ))

        if rows:
            insert_indicators_batch(rows)
            logger.info("Stored %d observations for %s", len(rows), indicator_code)

        return results

    def fetch_all(self) -> dict[str, list[dict]]:
        """Fetch all ECB indicators."""
        results = {}
        for code in ECB_INDICATORS:
            results[code] = self.fetch_indicator(code)
            time.sleep(1)  # be polite to ECB API
        return results

    def check_thresholds(self) -> list[dict]:
        """Compare latest values against alert thresholds."""
        breaches = []
        for code, meta in ECB_INDICATORS.items():
            history = get_indicator_history(code, limit=1)
            if not history:
                continue

            latest = history[0]
            value = latest["value"]

            breached = False
            threshold_type = None
            threshold_value = None

            if meta.get("alert_above") is not None and value > meta["alert_above"]:
                breached = True
                threshold_type = "above"
                threshold_value = meta["alert_above"]
            elif meta.get("alert_below") is not None and value < meta["alert_below"]:
                breached = True
                threshold_type = "below"
                threshold_value = meta["alert_below"]

            if breached:
                breaches.append({
                    "code": code,
                    "name": meta["name"],
                    "latest_value": value,
                    "latest_date": latest["date"],
                    "threshold_breached": True,
                    "threshold_type": threshold_type,
                    "threshold_value": threshold_value,
                    "alert_severity": "warning",
                    "context": meta["context"],
                })

        return breaches
