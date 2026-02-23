"""
Actionable portfolio recommendations.

Replaces alerts.py and digest.py. Generates portfolio-specific
recommendations via Claude when meaningful signals fire, and sends
them immediately via Telegram.
"""

import json
import logging
import os
from datetime import datetime

import anthropic

from storage.db import (
    get_all_holdings, get_total_portfolio_value,
    insert_recommendation, mark_recommendation_sent,
    get_recent_recommendations,
)
from analysis.indicators import analyze_all
from analysis.portfolio_mapper import compute_cash_drag, EXPOSURE_MAP
from utils.telegram import send_message as tg_send

logger = logging.getLogger(__name__)

BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")


def _get_client() -> anthropic.AnthropicBedrock:
    return anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)


# ---------------------------------------------------------------------------
# Portfolio context (shared across all signal types)
# ---------------------------------------------------------------------------

def _build_portfolio_context() -> str:
    """Build a text summary of current portfolio for the Claude prompt."""
    holdings = get_all_holdings()
    total = get_total_portfolio_value()
    cash_drag = compute_cash_drag()

    lines = [f"Total portfolio value: €{total:,.0f}", ""]
    lines.append("Holdings:")
    for h in holdings:
        pct = h.get("allocation_pct") or 0
        notes = f" — {h['notes']}" if h.get("notes") else ""
        lines.append(
            f"  {h['ticker']} ({h['name']}): €{h['value_eur']:,.0f} "
            f"({pct:.0f}%), type={h['type']}{notes}"
        )

    lines.append("")
    lines.append(
        f"Cash drag: €{cash_drag['cash_amount_eur']:,.0f} cash losing "
        f"~€{cash_drag['weekly_loss_eur']:.0f}/week to inflation "
        f"({cash_drag['inflation_rate_pct']}% annual)"
    )
    return "\n".join(lines)


def _build_macro_snapshot() -> str:
    """Build a concise summary of ALL current macro indicators for context."""
    all_data = analyze_all()
    if not all_data:
        return "(macro data unavailable)"

    lines = []
    for code, d in all_data.items():
        status = "OK"
        if d.get("threshold_breached"):
            status = f"BREACHED ({d['threshold_type']} {d['threshold_value']})"
        elif d.get("near_threshold"):
            status = f"WATCH ({d['threshold_type']} {d['threshold_value']})"

        direction = d.get("direction", "?")
        accel = d.get("acceleration", "?")
        unit = d.get("unit", "")
        val_str = f"{d['latest_value']}"
        if unit == "percent":
            val_str = f"{d['latest_value']:.2f}%"
        elif unit == "index":
            val_str = f"{d['latest_value']:.1f}"

        lines.append(
            f"  {d['name']} ({code}): {val_str} — {direction}, {accel} — {status}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Claude call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a portfolio intelligence advisor for a single individual investor.

You receive:
1. TRIGGERING SIGNAL — the specific breach/filing/event that triggered this review.
2. MACRO SNAPSHOT — current state of ALL tracked indicators (not just the trigger).
3. PORTFOLIO — the investor's full holdings.

Your job: use the triggering signal as the starting point, but ground your recommendation
in the FULL macro picture. If other indicators contradict or temper the signal, say so.
If multiple indicators confirm the signal, that strengthens the case.

Rules:
- Start with the triggering signal, then contextualize with the broader macro snapshot.
- If the trigger looks alarming but other indicators are calm, note that and lower confidence.
- If multiple indicators are flashing warnings simultaneously, note the convergence.
- Cite specific numbers from both the trigger AND supporting/contradicting indicators.
- Name affected holdings with their allocation %.
- Suggest a concrete action with reasoning (e.g. "Consider trimming X because Y").
- Include a confidence tag: [HIGH], [MEDIUM], or [LOW].
- Keep it under 300 words. No JSON, no markdown — plain text for a Telegram message.
- Be direct and factual. No hedging filler like "it's important to note".
"""


def _get_recommendation(portfolio_context: str, signal_context: str,
                        macro_snapshot: str) -> tuple[str, str]:
    """Call Claude with portfolio + signal + macro context. Returns (recommendation_text, confidence)."""
    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": (
                    f"TRIGGERING SIGNAL:\n{signal_context}\n\n"
                    f"MACRO SNAPSHOT (all tracked indicators):\n{macro_snapshot}\n\n"
                    f"PORTFOLIO:\n{portfolio_context}"
                ),
            }],
        )
        text = response.content[0].text.strip()

        # Extract confidence from the text
        confidence = "MEDIUM"
        for tag in ("[HIGH]", "[MEDIUM]", "[LOW]"):
            if tag in text:
                confidence = tag.strip("[]")
                break

        return text, confidence

    except Exception as e:
        logger.error("Claude recommendation call failed: %s", e)
        return "", ""


# ---------------------------------------------------------------------------
# Signal handlers
# ---------------------------------------------------------------------------

def on_threshold_breach(indicator: dict, ignore_cooldown: bool = False) -> bool:
    """Handle a macro indicator threshold breach.

    indicator dict must have: code, name, latest_value, threshold_value,
    threshold_type, latest_date, context. threshold_breached must be True.

    Returns True if a recommendation was generated and sent.
    """
    # Gate: only actual breaches, not WATCH zone
    if not indicator.get("threshold_breached"):
        return False

    signal_key = indicator["code"]

    # Cooldown: skip if same indicator triggered in last 24h
    if not ignore_cooldown:
        recent = get_recent_recommendations(signal_key, hours=24)
        if recent:
            logger.info("Skipping %s — recommendation sent %s", signal_key, recent[0]["created_at"])
            return False

    # Build signal context
    signal_context = (
        f"Threshold breach: {indicator['name']} ({indicator['code']})\n"
        f"Current value: {indicator['latest_value']} (as of {indicator.get('latest_date', 'N/A')})\n"
        f"Threshold: {indicator.get('threshold_type', '')} {indicator.get('threshold_value', '')}\n"
        f"Context: {indicator.get('context', '')}\n"
        f"Direction: {indicator.get('direction', 'unknown')}, "
        f"acceleration: {indicator.get('acceleration', 'unknown')}"
    )

    return _generate_and_send(
        signal_type="threshold_breach",
        signal_key=signal_key,
        signal_data=json.dumps(indicator, default=str),
        signal_context=signal_context,
    )


def on_filing_signal(filing: dict, analysis: dict | None):
    """Handle a new AMZN filing with analysis.

    Significance gate:
    - Form 4: only if analysis.is_unusual is True
    - 8-K, 10-Q, 10-K: always significant
    - Any filing with non-empty red_flags: always significant
    """
    filing_type = filing.get("filing_type", "").upper()
    accession = filing.get("accession_number", "unknown")

    # Gate check
    is_significant = False
    if filing_type in ("8-K", "10-Q", "10-K"):
        is_significant = True
    if analysis:
        if analysis.get("red_flags"):
            is_significant = True
        if analysis.get("is_unusual"):
            is_significant = True
    if not is_significant:
        logger.info("Skipping routine filing %s %s", filing.get("ticker"), filing_type)
        return

    signal_key = f"filing_{accession}"

    # Cooldown (though filings are unlikely to repeat)
    recent = get_recent_recommendations(signal_key, hours=24)
    if recent:
        return

    # Build signal context
    lines = [
        f"New {filing.get('ticker', 'AMZN')} {filing_type} filing",
        f"Filed: {filing.get('filed_date', 'N/A')}",
        f"URL: {filing.get('url', 'N/A')}",
    ]
    if analysis and isinstance(analysis, dict):
        for key in ("event_summary", "immediate_impact", "context",
                     "management_tone_assessment", "guidance_commentary"):
            val = analysis.get(key)
            if val:
                lines.append(f"{key.replace('_', ' ').title()}: {val}")
        red_flags = analysis.get("red_flags", [])
        if red_flags:
            lines.append(f"Red flags: {'; '.join(str(f) for f in red_flags)}")
        if analysis.get("is_unusual"):
            lines.append("This filing has been flagged as UNUSUAL.")

    _generate_and_send(
        signal_type="filing",
        signal_key=signal_key,
        signal_data=json.dumps({"filing": filing, "analysis": analysis}, default=str),
        signal_context="\n".join(lines),
    )


def on_policy_signal(event: dict, analysis: dict):
    """Handle a high-relevance policy event.

    Significance gate:
    - relevance_score > 0.5 AND severity in (warning, critical)
    - At least one holding has non-trivial impact
    """
    relevance = analysis.get("portfolio_relevance_score", 0)
    severity = analysis.get("severity", "info")
    if relevance <= 0.5 or severity not in ("warning", "critical"):
        return

    # Check that at least one holding has non-trivial impact
    impact = analysis.get("portfolio_impact", {})
    has_real_impact = any(
        v and "no impact" not in str(v).lower()
        for v in impact.values()
    )
    if not has_real_impact:
        return

    signal_key = f"policy_{event.get('url', event.get('title', 'unknown'))}"

    # Cooldown
    recent = get_recent_recommendations(signal_key, hours=24)
    if recent:
        return

    # Build signal context
    lines = [
        f"Policy event: {event.get('title', 'N/A')}",
        f"Source: {event.get('source', 'N/A')}",
        f"Date: {event.get('published_date', 'N/A')}",
        f"Relevance score: {relevance}",
        f"Severity: {severity}",
    ]
    summary = analysis.get("summary")
    if summary:
        lines.append(f"Summary: {summary}")
    if impact:
        lines.append("Portfolio impact:")
        for holding, desc in impact.items():
            lines.append(f"  {holding}: {desc}")
    consideration = analysis.get("action_consideration")
    if consideration:
        lines.append(f"Action consideration: {consideration}")

    _generate_and_send(
        signal_type="policy",
        signal_key=signal_key,
        signal_data=json.dumps({"event": event, "analysis": analysis}, default=str),
        signal_context="\n".join(lines),
    )


# ---------------------------------------------------------------------------
# Shared pipeline: context → Claude → Telegram → DB
# ---------------------------------------------------------------------------

def _generate_and_send(signal_type: str, signal_key: str,
                       signal_data: str | None, signal_context: str) -> bool:
    """Build portfolio context, call Claude, send via TG, log to DB.
    Returns True if recommendation was sent successfully."""
    portfolio_context = _build_portfolio_context()
    macro_snapshot = _build_macro_snapshot()

    recommendation_text, confidence = _get_recommendation(
        portfolio_context, signal_context, macro_snapshot
    )
    if not recommendation_text:
        logger.warning("Empty recommendation for %s/%s — skipping", signal_type, signal_key)
        return False

    now = datetime.utcnow().isoformat()
    rec_id = insert_recommendation(
        signal_type=signal_type,
        signal_key=signal_key,
        signal_data=signal_data,
        recommendation_text=recommendation_text,
        confidence=confidence,
        created_at=now,
    )

    if tg_send(recommendation_text, parse_mode=""):
        mark_recommendation_sent(rec_id, datetime.utcnow().isoformat())
        logger.info("Recommendation sent: %s/%s [%s]", signal_type, signal_key, confidence)
        return True
    else:
        logger.error("Failed to send recommendation via TG: %s/%s", signal_type, signal_key)
        return False
