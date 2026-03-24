"""
Claude-powered analysis of SEC filings and central bank minutes.

10-K and 10-Q use an agentic loop with two tools so Claude can navigate
to exactly the sections it needs rather than receiving a blind truncated dump.
8-K and Form 4 are short enough for a single-call analysis.
"""

import os
import re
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

# ---------------------------------------------------------------------------
# Filing agent tools
# ---------------------------------------------------------------------------

_SEARCH_TOOL = {
    "name": "search_filing",
    "description": (
        "Search the filing for a term and return surrounding context. "
        "Use this to locate financial figures (AWS revenue, operating income, "
        "free cash flow, capex), guidance language, risk factor changes, and "
        "management commentary. Each result shows the match position in the document."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "term": {
                "type": "string",
                "description": (
                    "Term to search for, e.g. 'AWS net sales', 'operating income', "
                    "'risk factors', 'guidance', 'headcount', 'capital expenditure'"
                ),
            },
            "context_chars": {
                "type": "integer",
                "description": "Characters of context around each match (default 2000)",
            },
            "max_results": {
                "type": "integer",
                "description": "Max matches to return (default 3)",
            },
        },
        "required": ["term"],
    },
}

_READ_TOOL = {
    "name": "read_chunk",
    "description": (
        "Read a chunk of the filing by document position (0–100%). "
        "Use 0% for the cover/business overview, 20–40% for risk factors, "
        "40–70% for MD&A and segment tables, 70–90% for financial statements, "
        "90–100% for notes and certifications."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "start_pct": {
                "type": "number",
                "description": "Start position as % of document (0–100)",
            },
            "length_chars": {
                "type": "integer",
                "description": "Characters to read from start position (default 15000, max 20000)",
            },
        },
        "required": ["start_pct"],
    },
}


def _tool_search_filing(raw_text: str, term: str,
                        context_chars: int = 2000, max_results: int = 3) -> str:
    context_chars = max(500, min(int(context_chars), 5000))
    max_results = max(1, min(int(max_results), 5))

    pattern = re.compile(re.escape(term), re.IGNORECASE)
    matches = list(pattern.finditer(raw_text))

    if not matches:
        # Retry with just the first word
        first_word = term.split()[0] if term.split() else term
        pattern = re.compile(re.escape(first_word), re.IGNORECASE)
        matches = list(pattern.finditer(raw_text))

    if not matches:
        return f"'{term}' not found in filing text."

    total = len(raw_text)
    parts = []
    for m in matches[:max_results]:
        start = max(0, m.start() - context_chars // 2)
        end = min(total, m.end() + context_chars // 2)
        pct = round(m.start() / total * 100, 1)
        parts.append(f"[~{pct}% through document]\n{raw_text[start:end]}")

    return "\n\n---\n\n".join(parts)


def _tool_read_chunk(raw_text: str, start_pct: float, length_chars: int = 15000) -> str:
    length_chars = max(1000, min(int(length_chars), 20000))
    total = len(raw_text)
    start = int(total * float(start_pct) / 100)
    end = min(total, start + length_chars)
    return (
        f"[Position: {start_pct:.0f}% — chars {start:,}–{end:,} of {total:,}]\n\n"
        f"{raw_text[start:end]}"
    )


def _analyze_filing_agentic(accession_number: str, filing_type: str,
                             raw_text: str) -> dict | None:
    """Agentic 10-K/10-Q analysis: Claude navigates to relevant sections via tools.

    Claude receives search_filing and read_chunk tools and iterates (max 8 turns)
    until it has enough data to produce the structured JSON output.
    Falls back to single-call analysis on any error.
    """
    prompt = FILING_PROMPTS.get(filing_type)
    if not prompt or not raw_text:
        return None

    total_chars = len(raw_text)
    initial_message = (
        f"Analyze this AMZN {filing_type} filing "
        f"(accession: {accession_number}, document length: {total_chars:,} chars).\n\n"
        f"Use search_filing to locate specific metrics and read_chunk to browse sections. "
        f"Suggested approach:\n"
        f"1. read_chunk(start_pct=0, length_chars=3000) — get period/context from the cover\n"
        f"2. search_filing('AWS') — find AWS segment revenue and growth\n"
        f"3. search_filing('operating income') — find segment operating margins\n"
        f"4. search_filing('guidance') or search_filing('outlook') — forward-looking language\n"
        f"5. search_filing('risk factors') — check for new or changed risks\n\n"
        f"Once you have sufficient data, output the JSON analysis."
    )

    messages = [{"role": "user", "content": initial_message}]
    client = _get_client()

    try:
        for iteration in range(8):
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=4096,
                system=prompt,
                tools=[_SEARCH_TOOL, _READ_TOOL],
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                text = next(
                    (b.text for b in response.content if b.type == "text"), ""
                )
                analysis = _extract_json(text)
                if analysis:
                    update_filing_analysis(accession_number, json.dumps(analysis))
                    logger.info(
                        "Agentic filing analysis complete: %s (%d tool turns)",
                        accession_number, iteration,
                    )
                    return analysis
                update_filing_analysis(accession_number, text)
                return {"raw_analysis": text}

            if response.stop_reason != "tool_use":
                logger.warning(
                    "Unexpected stop_reason '%s' for %s",
                    response.stop_reason, accession_number,
                )
                break

            # Execute tool calls and collect results
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                inp = block.input or {}
                if block.name == "search_filing":
                    result = _tool_search_filing(
                        raw_text,
                        term=str(inp.get("term", "")),
                        context_chars=inp.get("context_chars", 2000),
                        max_results=inp.get("max_results", 3),
                    )
                elif block.name == "read_chunk":
                    result = _tool_read_chunk(
                        raw_text,
                        start_pct=inp.get("start_pct", 0),
                        length_chars=inp.get("length_chars", 15000),
                    )
                else:
                    result = f"Unknown tool: {block.name}"

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })

            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        logger.warning("Filing agent exhausted iterations for %s", accession_number)

    except Exception as e:
        logger.error("Agentic filing analysis failed for %s: %s", accession_number, e)

    # Fall back to single-call analysis
    logger.info("Falling back to single-call analysis for %s", accession_number)
    return None


def _get_client() -> anthropic.AnthropicBedrock:
    return anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)


def analyze_filing(accession_number: str, filing_type: str,
                   raw_text: str) -> dict | None:
    """Analyze a filing using Claude. Returns parsed JSON analysis.

    10-K and 10-Q use the agentic loop (search + read tools) so Claude can
    navigate directly to the sections it needs. 8-K and Form 4 are short
    enough for a single-call analysis and don't benefit from tool use.
    """
    if not raw_text:
        logger.warning("No text to analyze for filing %s", accession_number)
        return None

    # Route long-form filings through the agentic navigator
    if filing_type in ("10-K", "10-Q"):
        result = _analyze_filing_agentic(accession_number, filing_type, raw_text)
        if result is not None:
            return result
        # Fall through to single-call if agent returned None

    prompt = FILING_PROMPTS.get(filing_type)
    if not prompt:
        logger.warning("No prompt template for filing type: %s", filing_type)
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
