"""
Claude-powered analysis of SEC filings and central bank minutes.
"""

import os
import json
import logging

import anthropic

from storage.db import update_filing_analysis, update_policy_analysis

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")

AMZN_10Q_PROMPT = """You are a senior equity research analyst covering Amazon (AMZN).
You are reading a quarterly SEC filing (10-Q).

Extract the following in structured JSON:

{
  "period": "Q4 2025",
  "total_revenue_billions": 187.4,
  "total_revenue_yoy_growth_pct": 12.1,
  "aws_revenue_billions": 24.2,
  "aws_revenue_yoy_growth_pct": 19.3,
  "aws_operating_margin_pct": 30.1,
  "operating_income_billions": 14.5,
  "free_cash_flow_billions": 8.2,
  "capex_billions": 22.6,
  "capex_guidance_commentary": "exact quote from filing about future capex plans",
  "headcount_change": "+5,200 vs prior quarter",
  "risk_factors_new": ["list of NEW risk factors not in prior filing"],
  "risk_factors_removed": ["list of risk factors REMOVED since prior filing"],
  "management_tone_keywords": ["disciplined", "cautious", "confident"],
  "management_tone_assessment": "defensive|neutral|aggressive",
  "guidance_commentary": "exact quote about forward guidance if any",
  "segments_commentary": {
    "aws": "summary of AWS-specific commentary",
    "retail": "summary of retail/advertising commentary",
    "other": "anything else notable"
  },
  "red_flags": ["anything unusual, concerning, or materially different from prior quarter"],
  "comparison_vs_prior_quarter": "what changed in tone/numbers/emphasis vs prior Q"
}

Be precise. Use exact numbers from the filing. Quote management language exactly.
If information is not available in the filing, use null, do not fabricate."""

AMZN_10K_PROMPT = AMZN_10Q_PROMPT.replace("quarterly SEC filing (10-Q)", "annual SEC filing (10-K)")

AMZN_8K_PROMPT = """You are a senior equity research analyst covering Amazon (AMZN).
You are reading a material event filing (8-K).

Extract the following in structured JSON:

{
  "event_type": "leadership_change|acquisition|guidance_revision|other",
  "event_summary": "2-3 sentence summary of the material event",
  "immediate_impact": "what this means for the stock near-term",
  "strategic_significance": "low|medium|high",
  "red_flags": ["anything concerning"],
  "context": "how this relates to AMZN's current business trajectory"
}

If information is not available in the filing, use null, do not fabricate."""

INSIDER_TRADING_PROMPT = """You are analyzing SEC Form 4 insider transaction filings for Amazon.

Given the transaction data, assess:
{
  "insider_name": "...",
  "insider_title": "...",
  "transaction_type": "sale|purchase|option_exercise",
  "shares_traded": 0,
  "price_per_share": 0.0,
  "total_value_usd": 0.0,
  "shares_remaining": 0,
  "is_10b5_1_plan": true,
  "is_unusual": false,
  "unusual_reason": null,
  "context": "brief assessment of what this signals"
}

Note: 10b5-1 pre-planned sales are routine and NOT signals.
Only flag as unusual if: volume is significantly above trailing average,
OR multiple insiders sell in same week outside of planned schedules,
OR transaction occurs shortly before known catalyst dates."""

FOMC_MINUTES_PROMPT = """You are a macro strategist reading FOMC meeting minutes.

Extract:
{
  "meeting_date": "January 28-29, 2026",
  "rate_decision": "hold at 4.25-4.50%",
  "vote_split": "11-1 (dissent: Name, reason)",
  "tone": "hawkish|dovish|balanced",
  "tone_shift_vs_prior": "more hawkish|unchanged|more dovish",
  "inflation_assessment": "summary of inflation discussion",
  "employment_assessment": "summary of labor market discussion",
  "forward_guidance_language": "exact key phrases about future policy",
  "forward_guidance_shift": "what changed from prior meeting's language",
  "key_risks_discussed": ["trade policy", "fiscal uncertainty"],
  "quantitative_tightening_commentary": "any changes to balance sheet policy",
  "dissent_reasoning": "why dissenters disagreed",
  "market_implications": "what this means for rates, bonds, equities"
}"""

ECB_MINUTES_PROMPT = """You are a European macro strategist reading ECB Governing Council
monetary policy accounts.

Extract:
{
  "meeting_date": "...",
  "rate_decision": "...",
  "tone": "hawkish|dovish|balanced",
  "tone_shift_vs_prior": "...",
  "inflation_assessment": "EU-specific inflation discussion",
  "growth_assessment": "EU economic growth outlook",
  "key_risks": ["list of risks discussed"],
  "forward_guidance": "exact language about future rate path",
  "dissenting_views": "summary of disagreements",
  "implications_for_eur": "impact on EUR/USD and European assets"
}"""

FILING_PROMPTS = {
    "10-Q": AMZN_10Q_PROMPT,
    "10-K": AMZN_10K_PROMPT,
    "8-K": AMZN_8K_PROMPT,
    "4": INSIDER_TRADING_PROMPT,
    "fomc": FOMC_MINUTES_PROMPT,
    "ecb": ECB_MINUTES_PROMPT,
}


def _get_client() -> anthropic.AnthropicBedrock:
    return anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)


def analyze_filing(accession_number: str, filing_type: str,
                   raw_text: str) -> dict | None:
    """Analyze a filing using Claude. Returns parsed JSON analysis."""
    prompt = FILING_PROMPTS.get(filing_type)
    if not prompt:
        logger.warning("No prompt template for filing type: %s", filing_type)
        return None

    if not raw_text:
        logger.warning("No text to analyze for filing %s", accession_number)
        return None

    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=prompt,
            messages=[{
                "role": "user",
                "content": f"Analyze this filing:\n\n{raw_text}",
            }],
        )

        content = response.content[0].text

        # Try to extract JSON from response
        analysis = _extract_json(content)
        if analysis:
            analysis_str = json.dumps(analysis)
            update_filing_analysis(accession_number, analysis_str)
            logger.info("Analyzed filing %s: %s", accession_number, filing_type)
            return analysis
        else:
            # Store raw text if JSON parsing fails
            update_filing_analysis(accession_number, content)
            logger.warning("Could not parse JSON from analysis of %s", accession_number)
            return {"raw_analysis": content}

    except Exception as e:
        logger.error("Claude analysis failed for %s: %s", accession_number, e)
        return None


def analyze_central_bank_minutes(url: str, source: str,
                                 raw_text: str) -> dict | None:
    """Analyze central bank minutes using Claude."""
    prompt_key = "fomc" if source == "fomc" else "ecb"
    prompt = FILING_PROMPTS.get(prompt_key)
    if not prompt or not raw_text:
        return None

    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=4096,
            system=prompt,
            messages=[{
                "role": "user",
                "content": f"Analyze these minutes:\n\n{raw_text}",
            }],
        )

        content = response.content[0].text
        analysis = _extract_json(content)

        if analysis:
            analysis_str = json.dumps(analysis)
            relevance = 0.8  # central bank minutes are always relevant
            update_policy_analysis(url, analysis_str, relevance)
            return analysis
        else:
            update_policy_analysis(url, content, 0.8)
            return {"raw_analysis": content}

    except Exception as e:
        logger.error("Claude analysis of central bank minutes failed: %s", e)
        return None


def _extract_json(text: str) -> dict | None:
    """Extract JSON from Claude's response, handling markdown code blocks."""
    import re

    # Try direct parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code block
    match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Try finding JSON object in text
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
