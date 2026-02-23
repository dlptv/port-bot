"""
Maps macro indicators + events to portfolio-specific impact.
Pure Python logic, no LLM calls. Deterministic mapping.
"""

import logging

from storage.db import get_all_holdings

logger = logging.getLogger(__name__)

EXPOSURE_MAP = {
    "us_equity_risk": {
        "holdings_affected": ["AMZN", "VWCE.DE"],
        "vwce_exposure_pct": 60,
        "total_portfolio_pct": 34,
        "triggers": [
            "T10Y2Y_below_0", "VIXCLS_above_25", "UNRATE_above_4.5",
            "us_tariff_policy", "us_fiscal_crisis",
        ],
    },
    "eu_equity_risk": {
        "holdings_affected": ["VWCE.DE"],
        "vwce_exposure_pct": 20,
        "total_portfolio_pct": 8,
        "triggers": ["ecb_rate_hike", "eu_recession", "eu_tariff_target"],
    },
    "usd_fx_risk": {
        "holdings_affected": ["AMZN"],
        "total_portfolio_pct": 10,
        "triggers": ["DTWEXBGS_move_above_2pct", "EURUSD_move_above_2pct"],
    },
    "inflation_risk": {
        "holdings_affected": ["cash_eur"],
        "total_portfolio_pct": 35,
        "triggers": [
            "CPIAUCSL_above_4", "ICP_HICP_above_3", "PCEPILFE_above_3",
        ],
    },
    "gold_correlation": {
        "holdings_affected": ["4GLD.DE"],
        "total_portfolio_pct": 10,
        "triggers": [
            "VIXCLS_above_30", "geopolitical_escalation", "real_rates_declining",
        ],
    },
}


def map_indicator_to_exposure(indicator_code: str, breach_type: str) -> list[dict]:
    """Given a breached indicator, return which portfolio exposures are affected."""
    trigger_key = f"{indicator_code}_{breach_type}"

    affected = []
    for exposure_name, exposure in EXPOSURE_MAP.items():
        for trigger in exposure["triggers"]:
            # Match exact or partial trigger patterns
            if trigger_key.startswith(trigger.split("_")[0]):
                affected.append({
                    "exposure": exposure_name,
                    "holdings": exposure["holdings_affected"],
                    "portfolio_pct": exposure["total_portfolio_pct"],
                    "notes": exposure.get("notes", ""),
                })
                break

    return affected


def map_policy_to_exposure(analysis: dict) -> list[dict]:
    """Given a policy analysis, return which portfolio exposures are affected."""
    affected = []
    impact = analysis.get("portfolio_impact", {})

    for holding_key, impact_desc in impact.items():
        if not impact_desc or "no impact" in str(impact_desc).lower():
            continue

        # Find matching exposure
        for exposure_name, exposure in EXPOSURE_MAP.items():
            for holding in exposure["holdings_affected"]:
                if holding.lower().replace(".", "") in holding_key.lower().replace("_", ""):
                    affected.append({
                        "exposure": exposure_name,
                        "holding": holding,
                        "impact": impact_desc,
                        "portfolio_pct": exposure["total_portfolio_pct"],
                    })
                    break

    return affected


def compute_cash_drag(cash_eur: float | None = None, annual_inflation_pct: float = 2.5) -> dict:
    """Compute the real value loss from uninvested cash.
    Reads cash amount from DB if not provided."""
    if cash_eur is None:
        cash_eur = 0
        for h in get_all_holdings():
            if h["type"] == "cash":
                cash_eur += h["value_eur"]
        if cash_eur == 0:
            cash_eur = 36000  # fallback

    weekly_loss = cash_eur * (annual_inflation_pct / 100) / 52
    monthly_loss = cash_eur * (annual_inflation_pct / 100) / 12
    annual_loss = cash_eur * (annual_inflation_pct / 100)

    return {
        "cash_amount_eur": cash_eur,
        "inflation_rate_pct": annual_inflation_pct,
        "weekly_loss_eur": round(weekly_loss, 2),
        "monthly_loss_eur": round(monthly_loss, 2),
        "annual_loss_eur": round(annual_loss, 2),
    }


def check_rebalancing(current_allocations: dict[str, float],
                      target_allocations: dict[str, float],
                      threshold_pct: float = 5.0) -> list[dict]:
    """Check if any allocation drifted more than threshold from target."""
    alerts = []
    for ticker, target in target_allocations.items():
        current = current_allocations.get(ticker, 0.0)
        drift = abs(current - target)
        if drift > threshold_pct:
            alerts.append({
                "ticker": ticker,
                "target_pct": target,
                "current_pct": current,
                "drift_pct": round(drift, 2),
                "action": "overweight" if current > target else "underweight",
            })
    return alerts
