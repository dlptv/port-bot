"""
Pure Python threshold + trend logic. No LLM calls.
Fast, deterministic, runs on every data fetch.
"""

import logging
from datetime import datetime, timedelta

from storage.db import get_indicator_history
from collectors.fred import INDICATORS as FRED_INDICATORS
from collectors.ecb import ECB_INDICATORS

logger = logging.getLogger(__name__)

ALL_INDICATORS = {}
ALL_INDICATORS.update({k: {**v, "source": "fred"} for k, v in FRED_INDICATORS.items()})
ALL_INDICATORS.update({k: {**v, "source": "ecb"} for k, v in ECB_INDICATORS.items()})


def analyze_indicator(code: str) -> dict | None:
    """Full analysis for a single indicator: value, trend, threshold, direction."""
    meta = ALL_INDICATORS.get(code)
    if not meta:
        return None

    history = get_indicator_history(code, limit=365)
    if not history:
        return None

    latest = history[0]
    latest_value = latest["value"]
    latest_date = latest["date"]

    now = datetime.utcnow()
    cutoffs = {
        "3m": (now - timedelta(days=90)).strftime("%Y-%m-%d"),
        "6m": (now - timedelta(days=180)).strftime("%Y-%m-%d"),
        "12m": (now - timedelta(days=365)).strftime("%Y-%m-%d"),
    }

    result = {
        "code": code,
        "name": meta["name"],
        "source": meta.get("source", "unknown"),
        "latest_value": latest_value,
        "latest_date": latest_date,
        "unit": meta.get("unit"),
        "context": meta.get("context", ""),
    }

    # Trends: current vs averages at cutoff periods
    for period, cutoff in cutoffs.items():
        past_values = [h["value"] for h in history if h["date"] <= cutoff]
        if past_values:
            past_avg = sum(past_values[:10]) / len(past_values[:10])
            result[f"trend_{period}"] = round(latest_value - past_avg, 4)
            result[f"value_{period}_ago"] = round(past_avg, 4)
        else:
            result[f"trend_{period}"] = None
            result[f"value_{period}_ago"] = None

    # Direction
    t3 = result.get("trend_3m")
    if t3 is not None:
        if t3 > 0.01:
            result["direction"] = "rising"
        elif t3 < -0.01:
            result["direction"] = "declining"
        else:
            result["direction"] = "flat"
    else:
        result["direction"] = "unknown"

    # Acceleration
    t6 = result.get("trend_6m")
    if t3 is not None and t6 is not None:
        abs3 = abs(t3)
        abs6_half = abs(t6) / 2  # normalize to same period
        if abs6_half == 0:
            result["acceleration"] = "stable"
        elif abs3 > abs6_half * 1.1:
            result["acceleration"] = "accelerating"
        elif abs3 < abs6_half * 0.9:
            result["acceleration"] = "decelerating"
        else:
            result["acceleration"] = "stable"
    else:
        result["acceleration"] = "unknown"

    # Threshold checking
    result["threshold_breached"] = False
    result["near_threshold"] = False
    result["threshold_type"] = None
    result["threshold_value"] = None
    result["alert_severity"] = None

    alert_below = meta.get("alert_below")
    alert_above = meta.get("alert_above")

    if alert_below is not None and latest_value < alert_below:
        result["threshold_breached"] = True
        result["threshold_type"] = "below"
        result["threshold_value"] = alert_below
        result["alert_severity"] = "warning"
    elif alert_above is not None and latest_value > alert_above:
        result["threshold_breached"] = True
        result["threshold_type"] = "above"
        result["threshold_value"] = alert_above
        result["alert_severity"] = "warning"
    else:
        # Check WATCH zone (within 20% of threshold)
        if alert_below is not None:
            range_size = max(abs(alert_below) * 0.2, 0.1)
            if latest_value - alert_below < range_size:
                result["near_threshold"] = True
                result["threshold_type"] = "approaching_below"
                result["threshold_value"] = alert_below
                result["alert_severity"] = "watch"

        if alert_above is not None and not result["near_threshold"]:
            range_size = max(abs(alert_above) * 0.2, 0.1)
            if alert_above - latest_value < range_size:
                result["near_threshold"] = True
                result["threshold_type"] = "approaching_above"
                result["threshold_value"] = alert_above
                result["alert_severity"] = "watch"

    return result


def analyze_all() -> dict[str, dict]:
    """Analyze all tracked indicators."""
    results = {}
    for code in ALL_INDICATORS:
        analysis = analyze_indicator(code)
        if analysis:
            results[code] = analysis
    return results


def get_breached_thresholds() -> list[dict]:
    """Return only indicators that have breached thresholds."""
    all_analysis = analyze_all()
    return [a for a in all_analysis.values() if a["threshold_breached"]]


def get_watched_indicators() -> list[dict]:
    """Return indicators near thresholds (WATCH zone)."""
    all_analysis = analyze_all()
    return [a for a in all_analysis.values()
            if a["near_threshold"] or a["threshold_breached"]]


def format_trend_arrow(value: float | None) -> str:
    """Return trend arrow for digest display."""
    if value is None:
        return "?"
    if value > 0.01:
        return "▲"
    elif value < -0.01:
        return "▼"
    return "─"
