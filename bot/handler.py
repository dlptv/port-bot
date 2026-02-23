"""
Telegram bot message handler.

Processes incoming messages from the authorized user:
- Photos: portfolio screenshot → extract holdings → update DB
- Free text: parse as portfolio update (merge with existing holdings)
- /check: run threshold + filing checks on demand, send recommendations
- /status: show current portfolio summary
"""

import json
import logging
import os
import re

import anthropic

from analysis.screenshot_analyzer import analyze_screenshots
from analysis.indicators import get_breached_thresholds
from storage.db import upsert_holdings, get_all_holdings, get_total_portfolio_value
from output.recommendations import on_threshold_breach
from utils.telegram import send_message, _escape

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")


def handle_portfolio_update(images: list[bytes], text: str | None, chat_id: int):
    """
    Callback for poll_updates(). Dispatches based on content:
    - Images present → portfolio screenshot update
    - /command → bot command
    - Free text → parse as portfolio data, merge with existing holdings
    """
    # Text only (no images)
    if not images and text:
        cmd = text.strip().split()[0].lower()
        if cmd == "/check":
            _handle_check()
        elif cmd == "/status":
            _handle_status()
        elif cmd == "/start":
            send_message("Portfolio Intelligence Agent is running. Send a screenshot to update holdings, /check to run signals, /status to see portfolio.")
        elif cmd.startswith("/"):
            send_message("Commands: /check (run signals now), /status (portfolio summary). Send a screenshot or text to update holdings.")
        else:
            _handle_text_update(text)
        return

    # Image → portfolio update (existing logic)
    logger.info("Received %d image(s) for portfolio update (chat_id=%d)", len(images), chat_id)
    send_message("Analyzing screenshot(s)...")

    result = analyze_screenshots(images, user_text=text)
    if not result or not result.get("holdings"):
        send_message(
            "Could not extract holdings from the screenshot(s). "
            "Please try again with a clearer image showing your portfolio overview."
        )
        return

    holdings = result["holdings"]

    valid = []
    for h in holdings:
        if not h.get("ticker") or not h.get("name") or not h.get("type"):
            logger.warning("Skipping holding with missing fields: %s", h)
            continue
        if h.get("value_eur") is None:
            h["value_eur"] = 0
        valid.append(h)
    holdings = valid

    if not holdings:
        send_message("Extracted data was incomplete (missing tickers/names). Please try a clearer screenshot.")
        return

    try:
        upsert_holdings(holdings)
    except Exception as e:
        logger.error("Failed to upsert holdings: %s", e)
        send_message(f"Database error: {_escape(str(e))}. Holdings were not saved.")
        return

    total = get_total_portfolio_value()
    lines = ["<b>Portfolio updated</b>\n"]

    for h in holdings:
        alloc = h.get("allocation_pct")
        alloc_str = f" ({alloc:.0f}%)" if alloc else ""
        value_str = f"{h['value_eur']:,.0f}"
        shares_str = f" | {h['shares']:.2f} shares" if h.get("shares") else ""
        lines.append(
            f"  {_escape(h['name'])}: {value_str} EUR{alloc_str}{shares_str}"
        )

    lines.append(f"\n<b>Total:</b> {total:,.0f} EUR")

    notes = result.get("extraction_notes")
    if notes:
        lines.append(f"\n<i>Notes: {_escape(str(notes))}</i>")

    send_message("\n".join(lines))
    logger.info("Portfolio updated: %d holdings, total=%.0f EUR", len(holdings), total)


def _handle_check():
    """Run threshold checks on demand and send any recommendations."""
    send_message("Running signal check...")
    try:
        breaches = get_breached_thresholds()
        if not breaches:
            send_message("No threshold breaches detected. All indicators within normal ranges.")
            return

        sent = 0
        for breach in breaches:
            if on_threshold_breach(breach, ignore_cooldown=True):
                sent += 1

        if sent == 0:
            names = ", ".join(b["code"] for b in breaches)
            send_message(
                f"{len(breaches)} breach(es) detected ({names}) but "
                f"recommendation generation failed. Check logs."
            )
        else:
            send_message(f"Done. {sent} recommendation(s) sent for {len(breaches)} breach(es).")
    except Exception as e:
        logger.error("/check failed: %s", e)
        send_message(f"Check failed: {_escape(str(e))}")


def _handle_status():
    """Send current portfolio summary."""
    holdings = get_all_holdings()
    if not holdings:
        send_message("No portfolio holdings in DB. Send a screenshot to set up.")
        return

    total = get_total_portfolio_value()
    lines = [f"<b>Portfolio</b> ({total:,.0f} EUR)\n"]

    for h in holdings:
        pct = h.get("allocation_pct") or 0
        notes = f"  {h['notes']}" if h.get("notes") else ""
        lines.append(f"  {h['ticker']}: {h['value_eur']:,.0f} EUR ({pct:.0f}%){notes}")

    send_message("\n".join(lines))


TEXT_UPDATE_PROMPT = """You are a portfolio data extraction assistant.

The user sent a text message describing portfolio holdings. Extract the holdings
and return ONLY valid JSON (no commentary, no markdown fences).

Current holdings already in the database:
{existing}

The user's message may say "in addition to" or "also have" — meaning MERGE with
the existing holdings. Or it may be a full replacement.

Rules:
- Return the COMPLETE merged list of holdings (existing + new).
- If the user updates an existing holding (same ticker), use the new values.
- German number format: "1.234,56" = 1234.56. "22k" = 22000.
- Determine type: etf, single_stock, commodity, bonds, cash, crypto, other.
- If a value is in USD, convert to EUR (use 1 USD ≈ 0.92 EUR unless stated otherwise).
- allocation_pct should be computed from value_eur relative to the total.

Return format:
{{
  "holdings": [
    {{
      "ticker": "AMZN",
      "name": "Amazon.com Inc",
      "shares": 47.857,
      "value_eur": 8535.12,
      "type": "single_stock",
      "currency": "USD",
      "sectors": null,
      "notes": null
    }}
  ],
  "total_value_eur": 103000.00,
  "extraction_notes": "any assumptions made"
}}
"""


def _handle_text_update(text: str):
    """Parse free-form text as portfolio data and merge with existing holdings."""
    send_message("Parsing portfolio info from text...")

    existing = get_all_holdings()
    existing_summary = "\n".join(
        f"  {h['ticker']} ({h['name']}): €{h['value_eur']:,.0f}, "
        f"type={h['type']}, shares={h.get('shares')}"
        for h in existing
    ) if existing else "(empty)"

    prompt = TEXT_UPDATE_PROMPT.format(existing=existing_summary)

    try:
        client = anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=prompt,
            messages=[{"role": "user", "content": text}],
        )

        raw = response.content[0].text
        result = _extract_json(raw)
        if not result or not result.get("holdings"):
            send_message("Could not parse holdings from your message. Try something like: \"I have 47 shares of AMZN worth €8500 and 22k cash\"")
            return

        holdings = result["holdings"]

        # Validate
        valid = []
        for h in holdings:
            if not h.get("ticker") or not h.get("name") or not h.get("type"):
                continue
            if h.get("value_eur") is None:
                h["value_eur"] = 0
            valid.append(h)

        if not valid:
            send_message("Extracted data was incomplete. Please try again with more detail.")
            return

        # Compute allocation_pct
        total = sum(h.get("value_eur", 0) for h in valid)
        if total > 0:
            for h in valid:
                if h.get("value_eur"):
                    h["allocation_pct"] = round(h["value_eur"] / total * 100, 1)

        upsert_holdings(valid)

        total = get_total_portfolio_value()
        lines = ["<b>Portfolio updated</b>\n"]
        for h in valid:
            alloc = h.get("allocation_pct")
            alloc_str = f" ({alloc:.0f}%)" if alloc else ""
            value_str = f"{h['value_eur']:,.0f}"
            shares_str = f" | {h['shares']:.2f} shares" if h.get("shares") else ""
            lines.append(
                f"  {_escape(h['name'])}: {value_str} EUR{alloc_str}{shares_str}"
            )
        lines.append(f"\n<b>Total:</b> {total:,.0f} EUR")

        notes = result.get("extraction_notes")
        if notes:
            lines.append(f"\n<i>Notes: {_escape(str(notes))}</i>")

        send_message("\n".join(lines))
        logger.info("Portfolio updated from text: %d holdings, total=%.0f EUR", len(valid), total)

    except Exception as e:
        logger.error("Text portfolio update failed: %s", e)
        send_message(f"Failed to parse: {_escape(str(e))}")


def _extract_json(text: str) -> dict | None:
    """Extract JSON from Claude's response."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass
    brace_start = text.find('{')
    if brace_start >= 0:
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[brace_start:i + 1])
                    except json.JSONDecodeError:
                        break
    return None
