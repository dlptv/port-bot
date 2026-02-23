"""
Claude-powered analysis of policy events.
Determines if a policy event affects the user's specific portfolio.
"""

import os
import json
import logging

import anthropic

from storage.db import update_policy_analysis, get_all_holdings, get_total_portfolio_value

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")

POLICY_ANALYSIS_PROMPT_TEMPLATE = """You are a political risk analyst assessing policy impact
on a European investor's portfolio.

The investor holds:
{holdings_description}
- Tax residence: Germany

Given the following policy document, assess:
{{
  "title": "...",
  "source": "whitehouse|fed_register|congress|ecb",
  "summary": "2-3 sentence summary of what this policy does",
  "sectors_affected": ["list of economic sectors directly impacted"],
  "geographic_impact": ["US", "EU", "China", "Global"],
  "portfolio_relevance_score": 0.0,
  "portfolio_impact": {{
{impact_keys}
  }},
  "historical_precedent": "has similar policy been enacted before? what happened to markets?",
  "severity": "info|warning|critical",
  "time_horizon": "immediate|weeks|months|structural",
  "action_consideration": "what should the investor THINK ABOUT (not do) in light of this"
}}

CRITICAL RULES:
- Do NOT give buy/sell advice. Describe impact and considerations.
- Be specific about WHICH holdings are affected and WHY.
- Score relevance honestly. Most policies score below 0.3 for this portfolio.
- Only score above 0.7 if policy DIRECTLY affects a held position or sector.
- "action_consideration" should be a question, not a directive.
"""

# Fallback for when DB is empty
FALLBACK_HOLDINGS_DESC = (
    "- 40% Global equity ETF (VWCE — Vanguard FTSE All-World, ~60% US, ~20% EU, ~10% Asia)\n"
    "- 10% Amazon (AMZN) — single stock\n"
    "- 10% Gold\n"
    "- 5% Bonds\n"
    "- 35% Cash (EUR)"
)


def _build_policy_prompt() -> str:
    """Build the policy analysis prompt dynamically from DB holdings."""
    holdings = get_all_holdings()
    if not holdings:
        holdings_desc = FALLBACK_HOLDINGS_DESC
        impact_keys = (
            '    "all_world_etf": "no impact|minor|moderate|significant — why",\n'
            '    "amzn": "no impact|minor|moderate|significant — why",\n'
            '    "gold": "no impact|minor|moderate|significant — why",\n'
            '    "bonds": "no impact|minor|moderate|significant — why",\n'
            '    "cash_eur": "no impact|minor|moderate|significant — why"'
        )
    else:
        lines = []
        impact_lines = []
        for h in holdings:
            alloc = h.get("allocation_pct")
            alloc_str = f"{alloc:.0f}%" if alloc else "?"
            notes = f" — {h['notes']}" if h.get("notes") else ""
            lines.append(f"- {alloc_str} {h['name']} ({h['ticker']}){notes}")

            key = h["ticker"].lower().replace(".", "_").replace("=", "_")
            impact_lines.append(
                f'    "{key}": "no impact|minor|moderate|significant — why"'
            )

        holdings_desc = "\n".join(lines)
        impact_keys = ",\n".join(impact_lines)

    return POLICY_ANALYSIS_PROMPT_TEMPLATE.format(
        holdings_description=holdings_desc,
        impact_keys=impact_keys,
    )


def _get_client() -> anthropic.AnthropicBedrock:
    return anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)


def analyze_policy_event(url: str, title: str, source: str,
                         raw_text: str) -> dict | None:
    """Analyze a policy event using Claude. Returns parsed JSON analysis."""
    if not raw_text:
        logger.warning("No text to analyze for policy event: %s", title)
        return None

    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=_build_policy_prompt(),
            messages=[{
                "role": "user",
                "content": (
                    f"Policy event from {source}:\n"
                    f"Title: {title}\n\n"
                    f"Full text:\n{raw_text}"
                ),
            }],
        )

        content = response.content[0].text

        # Extract JSON
        analysis = _extract_json(content)
        if analysis:
            relevance = analysis.get("portfolio_relevance_score", 0.0)
            analysis_str = json.dumps(analysis)
            update_policy_analysis(url, analysis_str, relevance)
            logger.info("Analyzed policy event '%s': relevance=%.2f", title, relevance)
            return analysis
        else:
            update_policy_analysis(url, content, 0.0)
            logger.warning("Could not parse JSON from policy analysis of '%s'", title)
            return {"raw_analysis": content}

    except Exception as e:
        logger.error("Claude policy analysis failed for '%s': %s", title, e)
        return None


def _extract_json(text: str) -> dict | None:
    """Extract JSON from Claude's response."""
    import re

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
