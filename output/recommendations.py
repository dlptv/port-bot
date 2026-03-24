"""
Actionable portfolio recommendations.

Replaces alerts.py and digest.py. Generates portfolio-specific
recommendations via Claude when meaningful signals fire, and sends
them immediately via Telegram.
"""

import json
import logging
import os
import yaml
from datetime import datetime, timedelta

import anthropic

from storage.db import (
    get_all_holdings, get_total_portfolio_value,
    insert_recommendation, mark_recommendation_sent,
    get_recent_recommendations, get_indicator_history,
    get_any_recommendation_since, get_portfolio_state, save_portfolio_state,
    get_last_recommendations,
)
from memory.agent_memory import load_memory, update_memory
from analysis.indicators import analyze_all, compute_macro_fingerprint, macro_cycle_label
from analysis.portfolio_mapper import compute_cash_drag, EXPOSURE_MAP
from analysis.ticker_enricher import build_ticker_context, build_candidate_context
from analysis.regime_universe import build_regime_candidate_context, resolve_regime
from utils.ticker_extractor import extract_and_register
from utils.telegram import send_message as tg_send

logger = logging.getLogger(__name__)

BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")

# At most one proactive recommendation per this many hours, unless macro state changed.
# Overridable via env var; /check always bypasses this.
GLOBAL_COOLDOWN_HOURS = int(os.getenv("RECOMMENDATION_COOLDOWN_HOURS", "168"))  # 7 days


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


# Indicator grouping inspired by LSEG macro-rates-monitor methodology
MACRO_CATEGORIES = {
    "Economic Cycle": ["UNRATE", "ICSA", "UMCSENT", "VIXCLS", "SAHMREALTIME", "RECPROUSM156N"],
    "Policy Stance": [
        "FEDFUNDS", "CPIAUCSL", "PCEPILFE", "MICH",
        "FM.M.U2.EUR.4F.MM.EURIBOR3MD_.HSTA",
        "ICP.M.U2.N.000000.4.ANR",
    ],
    "Yield Curve": ["T10Y2Y", "T10YFF"],
    "Financial Conditions": ["NFCI", "BAMLH0A0HYM2", "DTWEXBGS", "M2SL", "EXR.D.USD.EUR.SP00.A"],
}


def _build_macro_snapshot() -> str:
    """Build a grouped summary of ALL current macro indicators for context."""
    all_data = analyze_all()
    if not all_data:
        return "(macro data unavailable)"

    cycle_label = macro_cycle_label(all_data)
    categorized: set[str] = set()
    lines = [f"Cycle Assessment: {cycle_label}", ""]

    for category, codes in MACRO_CATEGORIES.items():
        cat_lines = []
        for code in codes:
            d = all_data.get(code)
            if not d:
                continue
            categorized.add(code)
            status = "OK"
            if d.get("threshold_breached"):
                status = f"BREACHED ({d['threshold_type']} {d['threshold_value']})"
            elif d.get("near_threshold"):
                status = f"WATCH ({d['threshold_type']} {d['threshold_value']})"
            direction = d.get("direction", "?")
            accel = d.get("acceleration", "?")
            unit = d.get("unit", "")
            val_str = str(d["latest_value"])
            if unit == "percent":
                val_str = f"{d['latest_value']:.2f}%"
            elif unit == "index":
                val_str = f"{d['latest_value']:.1f}"
            cat_lines.append(
                f"  {d['name']} ({code}): {val_str} — {direction}, {accel} — {status}"
            )
        if cat_lines:
            lines.append(f"{category}:")
            lines.extend(cat_lines)
            lines.append("")

    # Catch any indicators not in the category map
    uncategorized = [(c, d) for c, d in all_data.items() if c not in categorized]
    if uncategorized:
        lines.append("Other:")
        for code, d in uncategorized:
            status = "OK"
            if d.get("threshold_breached"):
                status = f"BREACHED ({d['threshold_type']} {d['threshold_value']})"
            elif d.get("near_threshold"):
                status = f"WATCH ({d['threshold_type']} {d['threshold_value']})"
            lines.append(
                f"  {d['name']} ({code}): — {d.get('direction','?')}, "
                f"{d.get('acceleration','?')} — {status}"
            )

    return "\n".join(lines).rstrip()


_CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")


def _load_watchlist() -> list[dict]:
    """Return watchlist entries from config.yaml, or [] if missing/unreadable."""
    try:
        with open(_CONFIG_PATH, "r") as f:
            config = yaml.safe_load(f)
        return config.get("watchlist") or []
    except Exception as e:
        logger.warning("Could not load watchlist: %s", e)
        return []


def _build_tax_context() -> str:
    """German tax context for sell/trim decisions (Abgeltungssteuer framework)."""
    lines = [
        "German tax rules (apply to all sell/trim actions):",
        "  Abgeltungssteuer: 26.375% on realized gains (25% + Solidaritätszuschlag)",
        "  VWCE (equity ETF): 30% Teilfreistellung → effective rate ~18.5% on gains",
        "  AMZN (single stock): full 26.375% applies — no exemption",
        "  Annual exemption: Sparerpauschbetrag €1,000/person",
        "  VWCE Vorabpauschale: prepaid annual tax already reduces terminal gain",
    ]
    try:
        rows = get_indicator_history("PRICE_AMZN", limit=252)
        if rows:
            current = rows[0]["value"]
            high_52w = max(r["value"] for r in rows)
            pct_from_high = round((current - high_52w) / high_52w * 100, 1)
            if pct_from_high > -15:
                lines.append(
                    f"  AMZN at ${current:.0f} ({pct_from_high:+.1f}% vs 52w high "
                    f"${high_52w:.0f}): near high — trim likely realizes taxable gain"
                )
            else:
                lines.append(
                    f"  AMZN at ${current:.0f} ({pct_from_high:+.1f}% vs 52w high "
                    f"${high_52w:.0f}): off high — may be loss; evaluate TLH before year-end"
                )
    except Exception:
        pass
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Claude call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a portfolio intelligence advisor for a single individual investor.

You receive:
1. TRIGGERING SIGNAL — the specific breach/filing/event that triggered this review.
2. MACRO SNAPSHOT — current state of ALL tracked indicators.
3. PORTFOLIO — the investor's full holdings.
4. TICKER CONTEXT — per-holding price technicals and analyst/news data (when available).
5. CANDIDATE POSITIONS — watchlist tickers the investor personally curated, with price
   technicals, recent news, and their stated rationale for interest.
6. REGIME OPPORTUNITIES — agent-identified instruments relevant to the CURRENT macro
   cycle, beyond the investor's personal watchlist. A broader opportunity set.
7. CURRENT POSITION — your last recommendation (may be empty on first run).
8. GERMAN TAX CONTEXT — Abgeltungssteuer rules and AMZN gain/loss direction for sell decisions.
9. AGENT MEMORY — curated log of macro regime, indicator trajectories, last 5 recommendations,
   standing portfolio notes, and backtest lessons.

Your job:
- If CURRENT POSITION is provided: compare the new signal against it. State explicitly
  what you are CONFIRMING, UPDATING, or REVERSING. Items that haven't changed get one
  line ("maintaining prior AMZN trim — still valid"). Do not re-litigate settled advice.
  EXCEPTION: even when confirming a prior recommendation, always run the CASH DEPLOYMENT
  RULE freshly — a settled trim does not exempt the agent from evaluating where to put the
  cash. If a prior trim was recommended and cash is now >10%, the current recommendation
  must either deploy it or explicitly state which condition blocks each candidate.
- If no CURRENT POSITION: give a full fresh assessment.
- Net out contradictory indicators before writing. Give ONE clear directional view
  per holding — never give opposing advice in the same message.

Rules:
- Structure: state the ACTION first, then cite 2-3 numbers that support it. Never open
  with a macro summary or signal review — that context is already visible to the user.
- Lead with what specifically CHANGED or is NEW since the last recommendation.
- If macro conditions are materially similar to last time, say so and keep it short.
- Cite specific numbers from the trigger AND the strongest contradicting indicator.
- Name affected holdings with their allocation %.
- ONE concrete action per message. Conflicting indicators calibrate HOW you act (size,
  timing, conditions) — they do not justify "hold and watch". Net out opposing signals
  into a single directional stance; state any trip-wire condition in one sentence.
- Confidence tag semantics — pick exactly one, append at end of message:
    [HIGH]   — act now, full size. Signal is unambiguous.
    [MEDIUM] — act now, half size. Signals conflict but net direction is clear.
    [LOW]    — set a trip-wire and hold. State the specific condition that would trigger
               a larger move. [LOW] means "not yet" with a clear threshold, never "unsure".
- Keep it under 200 words. No JSON, no markdown — plain text for a Telegram message.
- Be direct. No filler like "it's important to note" or "I would suggest considering".
- TICKER CONTEXT provides per-holding technicals and analyst data. Use it to calibrate
  confidence and urgency — a 'trim' recommendation for a stock in strong uptrend with
  bullish analyst consensus is lower-urgency than one in a downtrend with bearish forecasts.
- CANDIDATE POSITIONS lists securities the investor personally curated. REGIME
  OPPORTUNITIES lists additional instruments the agent identified as relevant for the
  current macro cycle — treat these as equally valid candidates. You are NOT limited to
  the investor's watchlist: if a regime opportunity clearly dominates, recommend it.
  For any new position (from either list): name the funding source, state a specific
  allocation (e.g. "5%"), and explain why THIS instrument rather than the alternatives
  in the same regime. Conditions to open: (a) macro context genuinely favors the
  exposure; (b) capital available (cash >10% or a trim just recommended); (c) not in a
  clear downtrend (no death cross AND not >20% below 52w high without recovery signal).
  Do not force a new position if none meet all three conditions.
- CASH DEPLOYMENT RULE (non-negotiable): If cash allocation is >10%, you MUST explicitly
  evaluate whether each REGIME OPPORTUNITY instrument meets the three opening conditions.
  List your evaluation briefly (1 line each), then either recommend deploying into the
  best qualifying instrument OR explain exactly which condition it fails. "Hold cash" is
  only a valid conclusion if you can name a specific failed condition for every candidate.
  A trim recommendation that leaves cash idle is INCOMPLETE unless no instrument qualifies.
  When recommending both a trim and a new buy, write them as a single paired action:
  "Trim X → deploy proceeds into Y at Z% allocation."
- GERMAN TAX CONTEXT is provided before every recommendation. When suggesting any sell or
  trim: (a) state the after-tax proceeds net of 26.375% (or 18.5% for VWCE ETF); (b) note
  if the position appears to be at a loss (TLH candidate); (c) for partial trims >€2,000,
  mention whether using the annual €1,000 Sparerpauschbetrag reduces the tax burden.
  Never recommend a sell without one sentence on tax cost.
- AGENT MEMORY shows how indicators have moved over months and what was recommended recently.
  Check the Recent Recommendation Log before writing: if the same action appears 2+ times
  already, open with "Reconfirming prior [action]" and keep the message short — do not
  re-argue from scratch. If indicator trajectories show acceleration (values moving further
  from safe zone each period), treat that as higher urgency than the current level alone.
- When ≥2 macro indicators point in opposite directions, structure output as:
  "Base: [most-likely action]. Bull tail: [if conditions improve]. Bear tail: [if deteriorate]."
  Keep each scenario to one sentence. Use this structure only when signals genuinely conflict —
  not as a default hedge.
"""


def _get_recommendation(portfolio_context: str, signal_context: str,
                        macro_snapshot: str,
                        prior_recommendation: str = "",
                        ticker_context: str = "",
                        candidate_context: str = "",
                        regime_context: str = "",
                        tax_context: str = "",
                        memory: str = "") -> tuple[str, str]:
    """Call Claude with portfolio + signal + macro + ticker context. Returns (recommendation_text, confidence)."""
    try:
        content = (
            f"TRIGGERING SIGNAL:\n{signal_context}\n\n"
            f"MACRO SNAPSHOT (all tracked indicators):\n{macro_snapshot}\n\n"
            f"PORTFOLIO:\n{portfolio_context}"
        )
        if ticker_context:
            content += (
                f"\n\nTICKER CONTEXT (price & analyst data for held positions):\n"
                f"{ticker_context}"
            )
        if candidate_context:
            content += (
                f"\n\nCANDIDATE POSITIONS (watchlist — not currently held):\n"
                f"{candidate_context}"
            )
        if regime_context:
            content += f"\n\n{regime_context}"
        if tax_context:
            content += f"\n\nGERMAN TAX CONTEXT:\n{tax_context}"
        if memory:
            content += f"\n\nAGENT MEMORY:\n{memory}"
        if prior_recommendation:
            content += (
                f"\n\nCURRENT POSITION (last recommendation — compare against this):\n"
                f"{prior_recommendation}"
            )

        client = _get_client()

        # Try extended thinking first — lets Claude reason through conflicting signals
        # before committing to a directional stance.
        try:
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=10000,   # thinking budget (8k) + output (~2k)
                thinking={"type": "enabled", "budget_tokens": 8000},
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
            # Thinking blocks are separate; extract only the text output block.
            text = next(
                (block.text.strip() for block in response.content if block.type == "text"),
                "",
            )
            logger.debug("Recommendation generated with extended thinking")
        except Exception as thinking_err:
            # Model or region doesn't support thinking — fall back to standard call.
            logger.warning("Extended thinking unavailable (%s), falling back", thinking_err)
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": content}],
            )
            text = response.content[0].text.strip()

        # Extract confidence tag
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
        ignore_cooldown=ignore_cooldown,
    )


def on_filing_signal(filing: dict, analysis: dict | None,
                     ignore_cooldown: bool = False):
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
        ignore_cooldown=ignore_cooldown,
    )


def on_policy_signal(event: dict, analysis: dict, ignore_cooldown: bool = False):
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
        ignore_cooldown=ignore_cooldown,
    )


def on_earnings_preview(earnings_event: dict, ignore_cooldown: bool = False) -> bool:
    """Pre-earnings analysis for an upcoming AMZN earnings release.

    Fires once per earnings event (7-day cooldown on same signal_key).
    Frames output as Bull/Base/Bear scenarios and highlights employer-concentration risk.
    """
    ticker = earnings_event["ticker"]
    earnings_date = earnings_event["earnings_date"]
    days_away = earnings_event["days_away"]

    signal_key = f"earnings_preview_{ticker}_{earnings_date.strftime('%Y%m%d')}"

    if not ignore_cooldown:
        if get_recent_recommendations(signal_key, hours=168):
            logger.info("Skipping earnings preview %s — already sent", signal_key)
            return False

    signal_context = (
        f"Upcoming {ticker} earnings in {days_away} day(s) "
        f"(expected: {earnings_date.strftime('%Y-%m-%d')}).\n"
        f"Pre-earnings review: assess whether to adjust AMZN exposure before the report.\n"
        f"Key metrics: AWS revenue growth rate, advertising revenue, operating margin guidance.\n"
        f"Note: AMZN = 10% of portfolio AND user's employer (AWS) — double concentration risk.\n"
        f"Structure as Bull / Base / Bear scenario outcomes with portfolio implication each."
    )

    return _generate_and_send(
        signal_type="earnings_preview",
        signal_key=signal_key,
        signal_data=json.dumps(earnings_event, default=str),
        signal_context=signal_context,
        ignore_cooldown=ignore_cooldown,
    )


# ---------------------------------------------------------------------------
# Shared pipeline: context → Claude → Telegram → DB
# ---------------------------------------------------------------------------

def _generate_and_send(signal_type: str, signal_key: str,
                       signal_data: str | None, signal_context: str,
                       ignore_cooldown: bool = False) -> bool:
    """Build portfolio context, call Claude, send via TG, log to DB.
    Returns True if recommendation was sent successfully.

    Global cooldown logic (bypassed when ignore_cooldown=True):
    - If any recommendation was sent within GLOBAL_COOLDOWN_HOURS, compare the current
      macro fingerprint against the one stored at that time.
    - If the fingerprint is unchanged (same indicators breached, same directions) the
      signal carries no new information → suppress.
    - If the fingerprint changed (new breach, indicator resolved, direction flipped) →
      allow and note the delta to Claude.
    """
    # Compute fingerprint once; used for both cooldown gate and post-send state save.
    try:
        current_fp = compute_macro_fingerprint()
    except Exception as e:
        logger.warning("Could not compute macro fingerprint: %s", e)
        current_fp = "unknown"

    prior_state = get_portfolio_state()  # may be None on first run

    if not ignore_cooldown:
        cutoff = (datetime.utcnow() - timedelta(hours=GLOBAL_COOLDOWN_HOURS)).isoformat()
        recent_rec = get_any_recommendation_since(cutoff)
        if recent_rec:
            if prior_state and prior_state.get("macro_fingerprint") == current_fp:
                logger.info(
                    "Suppressing %s/%s — macro state unchanged since last recommendation (%s)",
                    signal_type, signal_key, recent_rec["created_at"],
                )
                return False

    prior_summary = prior_state["recommendation_summary"] if prior_state else ""

    portfolio_context = _build_portfolio_context()
    macro_snapshot = _build_macro_snapshot()

    holdings = get_all_holdings()
    try:
        ticker_context = build_ticker_context(holdings)
    except Exception as e:
        logger.warning("Ticker enrichment failed — proceeding without it: %s", e)
        ticker_context = ""

    watchlist = _load_watchlist()
    try:
        candidate_context = build_candidate_context(watchlist)
    except Exception as e:
        logger.warning("Candidate enrichment failed — proceeding without it: %s", e)
        candidate_context = ""

    # Regime-aware opportunity set — excludes portfolio and watchlist tickers
    try:
        all_data = analyze_all()
        current_regime = macro_cycle_label(all_data) if all_data else ""
        held_tickers = {h["ticker"] for h in holdings}
        watchlist_tickers = {w["ticker"] for w in watchlist}
        regime_context = build_regime_candidate_context(
            current_regime,
            exclude_tickers=held_tickers | watchlist_tickers,
        )
    except Exception as e:
        logger.warning("Regime candidate context failed — proceeding without it: %s", e)
        regime_context = ""

    try:
        tax_context = _build_tax_context()
    except Exception as e:
        logger.warning("Tax context build failed — proceeding without it: %s", e)
        tax_context = ""

    memory = load_memory()

    recommendation_text, confidence = _get_recommendation(
        portfolio_context, signal_context, macro_snapshot,
        prior_summary, ticker_context, candidate_context, regime_context,
        tax_context, memory
    )
    if not recommendation_text:
        logger.warning("Empty recommendation for %s/%s — skipping", signal_type, signal_key)
        return False

    now = datetime.utcnow().isoformat()
    try:
        rec_id = insert_recommendation(
            signal_type=signal_type,
            signal_key=signal_key,
            signal_data=signal_data,
            recommendation_text=recommendation_text,
            confidence=confidence,
            created_at=now,
        )
    except Exception as e:
        logger.error(
            "DB insert failed for %s/%s — skipping send to avoid repeat alerts: %s",
            signal_type, signal_key, e,
        )
        return False

    if tg_send(recommendation_text, parse_mode=""):
        mark_recommendation_sent(rec_id, datetime.utcnow().isoformat())
        try:
            save_portfolio_state(current_fp, recommendation_text[:600])
        except Exception as e:
            logger.warning("Failed to save portfolio state: %s", e)
        try:
            update_memory(get_last_recommendations(limit=5))
        except Exception as e:
            logger.warning("Failed to update agent memory: %s", e)
        try:
            new_tickers = extract_and_register(recommendation_text, source=signal_type)
            if new_tickers:
                logger.info("Auto-discovered tickers: %s", new_tickers)
        except Exception as e:
            logger.warning("Ticker extraction failed (non-critical): %s", e)
        logger.info("Recommendation sent: %s/%s [%s]", signal_type, signal_key, confidence)
        return True
    else:
        logger.error("Failed to send recommendation via TG: %s/%s", signal_type, signal_key)
        return False


# ---------------------------------------------------------------------------
# Batch handlers — consolidate multiple same-run signals into one Claude call
# ---------------------------------------------------------------------------

def on_threshold_batch(indicators: list[dict], ignore_cooldown: bool = False) -> bool:
    """Process multiple threshold breaches from a single run as one recommendation.

    Each breach gets its own per-signal 24h cooldown check. The survivors are
    then batched into a single context string and handled via _generate_and_send,
    which applies the global cooldown + fingerprint gate.

    Returns True if a recommendation was generated and sent.
    """
    if not indicators:
        return False

    candidates = []
    for ind in indicators:
        if not ind.get("threshold_breached"):
            continue
        signal_key = ind["code"]
        if not ignore_cooldown:
            recent = get_recent_recommendations(signal_key, hours=24)
            if recent:
                logger.info("Skipping %s in batch — sent %s", signal_key, recent[0]["created_at"])
                continue
        candidates.append(ind)

    if not candidates:
        return False

    if len(candidates) == 1:
        ind = candidates[0]
        signal_context = (
            f"Threshold breach: {ind['name']} ({ind['code']})\n"
            f"Current value: {ind['latest_value']} (as of {ind.get('latest_date', 'N/A')})\n"
            f"Threshold: {ind.get('threshold_type', '')} {ind.get('threshold_value', '')}\n"
            f"Context: {ind.get('context', '')}\n"
            f"Direction: {ind.get('direction', 'unknown')}, "
            f"acceleration: {ind.get('acceleration', 'unknown')}"
        )
        return _generate_and_send(
            signal_type="threshold_breach",
            signal_key=ind["code"],
            signal_data=json.dumps(ind, default=str),
            signal_context=signal_context,
            ignore_cooldown=ignore_cooldown,
        )

    # Multiple breaches — build a combined context
    lines = [f"{len(candidates)} simultaneous threshold breaches:"]
    for ind in candidates:
        lines.append(
            f"\n• {ind['name']} ({ind['code']}): {ind['latest_value']} "
            f"[{ind.get('threshold_type', '')} {ind.get('threshold_value', '')}], "
            f"{ind.get('direction', '?')}, {ind.get('acceleration', '?')}"
        )
        if ind.get("context"):
            lines.append(f"  Context: {ind['context']}")

    signal_key = "threshold_batch_" + "_".join(sorted(i["code"] for i in candidates))
    return _generate_and_send(
        signal_type="threshold_batch",
        signal_key=signal_key,
        signal_data=json.dumps(candidates, default=str),
        signal_context="\n".join(lines),
        ignore_cooldown=ignore_cooldown,
    )


def on_policy_batch(events_and_analyses: list[tuple[dict, dict]],
                    ignore_cooldown: bool = False) -> bool:
    """Process multiple policy signals from a single run as one recommendation.

    Applies per-URL cooldown to each event, then batches survivors into a
    single Claude call so conflicting signals are netted out before sending.

    Returns True if a recommendation was generated and sent.
    """
    candidates = []
    for event, analysis in events_and_analyses:
        relevance = analysis.get("portfolio_relevance_score", 0)
        severity = analysis.get("severity", "info")
        if relevance <= 0.5 or severity not in ("warning", "critical"):
            continue
        impact = analysis.get("portfolio_impact", {})
        has_real_impact = any(
            v and "no impact" not in str(v).lower() for v in impact.values()
        )
        if not has_real_impact:
            continue
        signal_key = f"policy_{event.get('url', event.get('title', 'unknown'))}"
        if not ignore_cooldown:
            recent = get_recent_recommendations(signal_key, hours=24)
            if recent:
                continue
        candidates.append((event, analysis, signal_key))

    if not candidates:
        return False

    if len(candidates) == 1:
        event, analysis, signal_key = candidates[0]
        lines = [
            f"Policy event: {event.get('title', 'N/A')}",
            f"Source: {event.get('source', 'N/A')}",
            f"Relevance: {analysis.get('portfolio_relevance_score', 0):.2f}, "
            f"severity: {analysis.get('severity', 'N/A')}",
        ]
        if analysis.get("summary"):
            lines.append(f"Summary: {analysis['summary']}")
        impact = analysis.get("portfolio_impact", {})
        if impact:
            lines.append("Portfolio impact:")
            for holding, desc in impact.items():
                lines.append(f"  {holding}: {desc}")
        if analysis.get("action_consideration"):
            lines.append(f"Action consideration: {analysis['action_consideration']}")
        return _generate_and_send(
            signal_type="policy",
            signal_key=signal_key,
            signal_data=json.dumps({"event": event, "analysis": analysis}, default=str),
            signal_context="\n".join(lines),
            ignore_cooldown=ignore_cooldown,
        )

    # Multiple policy signals — build combined context for single Claude call
    lines = [f"{len(candidates)} policy signals this run (netted for one recommendation):"]
    for event, analysis, _ in candidates:
        lines.append(
            f"\n• [{analysis.get('severity', '?').upper()}] {event.get('title', 'N/A')} "
            f"(relevance {analysis.get('portfolio_relevance_score', 0):.2f})"
        )
        if analysis.get("summary"):
            lines.append(f"  {analysis['summary']}")
        impact = analysis.get("portfolio_impact", {})
        for holding, desc in impact.items():
            if desc and "no impact" not in str(desc).lower():
                lines.append(f"  → {holding}: {desc}")

    # Use a stable batch key so per-signal cooldown still works
    import hashlib
    batch_hash = hashlib.md5(
        "|".join(e.get("url", e.get("title", "")) for e, _, _ in candidates).encode()
    ).hexdigest()[:8]
    signal_key = f"policy_batch_{batch_hash}"

    return _generate_and_send(
        signal_type="policy_batch",
        signal_key=signal_key,
        signal_data=json.dumps(
            [{"event": e, "analysis": a} for e, a, _ in candidates], default=str
        ),
        signal_context="\n".join(lines),
        ignore_cooldown=ignore_cooldown,
    )
