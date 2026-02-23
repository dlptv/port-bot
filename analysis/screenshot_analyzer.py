"""
Claude Vision-powered analysis of broker screenshots.

Takes base64-encoded images (+ optional user text) and extracts
portfolio holdings as structured JSON.
"""

import os
import json
import base64
import logging
import re

import anthropic

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")

SCREENSHOT_PROMPT = """You are a portfolio data extraction assistant.

The user is sending one or more screenshots from a brokerage app (e.g., Trade Republic,
Scalable Capital, DKB, Interactive Brokers, or any other German/EU broker).

Extract ALL visible holdings and return a JSON object.

RULES:
1. Return ONLY valid JSON — no commentary, no markdown fences.
2. German number format: comma = decimal, period = thousands separator.
   "1.234,56" means 1234.56.  Convert ALL numbers to standard float format.
3. For each holding, determine the "type" field:
   - "etf" for ETFs / index funds
   - "single_stock" for individual stocks
   - "commodity" for gold, silver, etc.
   - "bonds" for bonds / fixed income
   - "cash" for cash / savings / uninvested balance
   - "crypto" for cryptocurrency
   - "other" if none of the above
4. If ticker is visible, use the exact ticker. If not, infer it from the name
   (e.g., "Vanguard FTSE All-World" → "VWCE.DE").
5. If shares count is not visible, set shares to null.
6. If a value is shown in a currency other than EUR, note the currency.
   Still provide value_eur as your best estimate (use the exchange rate context if given).
7. Include cash/uninvested balance as a holding with type "cash".
8. If the user provides additional text context, use it to fill in gaps.
9. allocation_pct should be computed from values if not shown directly.

Return format:
{
  "holdings": [
    {
      "ticker": "VWCE.DE",
      "name": "Vanguard FTSE All-World UCITS ETF",
      "shares": 42.5,
      "value_eur": 6340.00,
      "type": "etf",
      "currency": "EUR",
      "sectors": null,
      "notes": null
    }
  ],
  "total_value_eur": 103000.00,
  "extraction_notes": "any issues or assumptions made during extraction"
}
"""


def _get_client() -> anthropic.AnthropicBedrock:
    return anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)


def _extract_json(text: str) -> dict | None:
    """Extract JSON from Claude's response, handling markdown code blocks."""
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


def analyze_screenshots(images: list[bytes], user_text: str | None = None) -> dict | None:
    """
    Analyze broker screenshots to extract portfolio holdings.

    Args:
        images: List of raw image bytes (JPEG/PNG).
        user_text: Optional text the user sent with the images.

    Returns:
        Parsed dict with "holdings" list, or None on failure.
    """
    if not images:
        logger.warning("No images provided for screenshot analysis")
        return None

    # Build multi-image content blocks
    content = []
    for img_bytes in images:
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        # Detect media type from magic bytes
        media_type = "image/jpeg"
        if img_bytes[:8] == b'\x89PNG\r\n\x1a\n':
            media_type = "image/png"

        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": b64,
            },
        })

    # Add user text if provided
    text_parts = ["Extract all portfolio holdings from these broker screenshot(s)."]
    if user_text:
        text_parts.append(f"\nAdditional context from user: {user_text}")
    content.append({"type": "text", "text": "\n".join(text_parts)})

    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=SCREENSHOT_PROMPT,
            messages=[{"role": "user", "content": content}],
        )

        raw = response.content[0].text
        result = _extract_json(raw)
        if not result:
            logger.error("Could not parse JSON from screenshot analysis: %s", raw[:500])
            return None

        holdings = result.get("holdings", [])
        if not holdings:
            logger.warning("No holdings extracted from screenshots")
            return None

        # Compute allocation_pct if missing
        total = result.get("total_value_eur") or sum(h.get("value_eur", 0) for h in holdings)
        if total > 0:
            for h in holdings:
                if h.get("allocation_pct") is None and h.get("value_eur"):
                    h["allocation_pct"] = round(h["value_eur"] / total * 100, 1)

        logger.info("Extracted %d holdings from %d screenshot(s), total=%.0f EUR",
                     len(holdings), len(images), total)
        return result

    except Exception as e:
        logger.error("Screenshot analysis failed: %s", e)
        return None
