"""
Backtesting engine: generate and evaluate historical portfolio recommendations.

RLHF loop:
  1. run_backtest(date)         — simulate the agent at a past date using only
                                  data visible then; store the prediction
  2. evaluate_pending_backtests — once a prediction is ≥90 days old, score it
                                  against actual price/macro outcomes (CORRECT /
                                  MIXED / WRONG)
  3. append_backtest_lessons    — distill patterns from scored evaluations into
                                  ## Backtest Lessons in agent_memory.md, which
                                  is injected into every future live prompt

The lessons section acts as the "weight update": systematic biases the agent
exhibited historically surface as explicit rules the live model reads before
every recommendation.
"""

import logging
import os
from datetime import datetime

import anthropic

from analysis.indicators import analyze_all, macro_cycle_label
from analysis.retrospective import _get_price_changes_since, _get_macro_changes_since
from analysis.ticker_enricher import build_ticker_context
from analysis.regime_universe import (
    build_regime_candidate_context,
    get_regime_tickers,
    resolve_regime,
)
from memory.agent_memory import load_memory
from output.recommendations import (
    MACRO_CATEGORIES,
    _build_portfolio_context,
    _build_tax_context,
)
from storage.db import (
    get_all_holdings,
    insert_backtest_prediction,
    get_pending_backtest_evaluations,
    update_backtest_outcome,
    get_evaluated_backtests,
)

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

BACKTEST_SYSTEM_PROMPT = """You are a portfolio intelligence advisor reconstructing what the correct
portfolio action should have been at a specific past date.

You receive:
1. HISTORICAL DATE — the point in time you are analyzing
2. HISTORICAL MACRO SNAPSHOT — indicator values exactly as they were on that date
3. PORTFOLIO — the investor's holdings (current composition used as approximation)
4. HISTORICAL TICKER CONTEXT — price technicals computed only from data up to that date
5. GERMAN TAX CONTEXT — Abgeltungssteuer rules for sell/trim decisions
6. AGENT MEMORY — current memory including any prior backtest lessons

Rules (same as live recommendations):
- Use ONLY information that would have been available on the given date.
  Do not reference events you know happened after that date.
- State the action first, then cite 2–3 numbers that support it.
- ONE concrete directional stance per message.
- Name affected holdings and their allocation %.
- For sells/trims: include one sentence on German tax cost (26.375%, or 18.5%
  effective for VWCE ETF with Teilfreistellung).
- Confidence tag at end: [HIGH], [MEDIUM], or [LOW]
- Under 200 words, plain text."""

BACKTEST_EVAL_PROMPT = """You are evaluating a historical portfolio recommendation against actual
market outcomes. You have a RETURN LANDSCAPE showing what every relevant
instrument returned since the recommendation date — use it to judge whether
the agent picked the BEST available action or just a correct one.

Assess:
1. Was the directional call correct?
2. Was the recommended instrument the OPTIMAL choice from the full return
   landscape, or did something else clearly dominate?
3. One concrete lesson — name the specific instrument or indicator pattern
   the agent should weight differently next time.

Classify with exactly one of these words on the first line:
  CORRECT — direction was right AND the recommended instrument was among
            the top performers available
  MIXED   — direction right but a better instrument was available, or
            sizing/timing was meaningfully off
  WRONG   — the directional call was incorrect

Then write 3–4 sentences including the missed opportunity if any.
200 words maximum."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_historical_macro_snapshot(all_data: dict) -> str:
    """Format pre-computed historical all_data into a grouped macro snapshot string."""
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
            unit = d.get("unit", "")
            val_str = (f"{d['latest_value']:.2f}%" if unit == "percent"
                       else f"{d['latest_value']:.1f}" if unit == "index"
                       else str(d["latest_value"]))
            cat_lines.append(
                f"  {d['name']} ({code}): {val_str} — "
                f"{d.get('direction','?')}, {d.get('acceleration','?')} — {status}"
            )
        if cat_lines:
            lines.append(f"{category}:")
            lines.extend(cat_lines)
            lines.append("")

    uncategorized = [(c, d) for c, d in all_data.items() if c not in categorized]
    if uncategorized:
        lines.append("Other:")
        for code, d in uncategorized:
            status = "BREACHED" if d.get("threshold_breached") else (
                "WATCH" if d.get("near_threshold") else "OK")
            lines.append(
                f"  {d['name']} ({code}): — "
                f"{d.get('direction','?')}, {d.get('acceleration','?')} — {status}"
            )

    return "\n".join(lines).rstrip()


def _build_signal_context(as_of_date: str, all_data: dict) -> str:
    """Derive the triggering signal from the macro state at the given date."""
    breached = [d for d in all_data.values() if d.get("threshold_breached")]
    watched = [d for d in all_data.values()
               if d.get("near_threshold") and not d.get("threshold_breached")]
    cycle = macro_cycle_label(all_data)

    lines = [
        f"HISTORICAL BACKTEST — as of {as_of_date}",
        f"Macro cycle on this date: {cycle}",
        "",
    ]
    if breached:
        lines.append(f"Threshold breaches active on {as_of_date}:")
        for d in breached:
            lines.append(
                f"  {d['name']} ({d['code']}): {d['latest_value']} "
                f"[{d.get('threshold_type','')} {d.get('threshold_value','')}]"
            )
    else:
        lines.append(f"No threshold breaches on {as_of_date}.")

    if watched:
        lines.append("Watch zone:")
        for d in watched:
            lines.append(
                f"  {d['name']} ({d['code']}): {d['latest_value']} "
                f"[approaching {d.get('threshold_value','')}]"
            )

    lines += ["", "What should the portfolio action have been on this date?"]
    return "\n".join(lines)


def _call_claude(system_prompt: str, content: str,
                 max_tokens: int = 10000) -> str:
    """Call Claude with optional extended thinking. Returns text or ''."""
    client = anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)
    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=max_tokens,
            thinking={"type": "enabled", "budget_tokens": 8000},
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        return next(
            (b.text.strip() for b in response.content if b.type == "text"), ""
        )
    except Exception:
        # Thinking unavailable (region / model) — fall back
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=min(max_tokens, 1024),
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        return response.content[0].text.strip()


def _parse_confidence(text: str) -> str:
    for tag in ("[HIGH]", "[MEDIUM]", "[LOW]"):
        if tag in text:
            return tag.strip("[]")
    return "MEDIUM"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_backtest(as_of_date: str) -> int | None:
    """Generate a historical recommendation as of as_of_date and store it.

    as_of_date: 'YYYY-MM-DD'
    Returns the new backtest_predictions row id, or None on failure.
    """
    logger.info("Running backtest for %s", as_of_date)

    # Historical macro state — no data after as_of_date visible
    all_data = analyze_all(as_of_date=as_of_date)
    if not all_data:
        logger.error("No macro data available for %s — cannot run backtest", as_of_date)
        return None

    signal_context = _build_signal_context(as_of_date, all_data)
    macro_snapshot = _build_historical_macro_snapshot(all_data)

    # Portfolio composition (no historical snapshots — use current with note)
    portfolio_context = (
        _build_portfolio_context()
        + "\n\n(Portfolio composition is current — used as approximation for this backtest.)"
    )

    # Historical price technicals — DB-only, no live fetch, no news
    holdings = get_all_holdings()
    ticker_context = build_ticker_context(holdings, as_of_date=as_of_date)

    # Regime opportunities — instruments beyond the 3-item watchlist
    held_tickers = {h["ticker"] for h in holdings}
    try:
        regime_context = build_regime_candidate_context(
            macro_cycle_label(all_data),
            exclude_tickers=held_tickers,
            as_of_date=as_of_date,
        )
    except Exception as e:
        logger.warning("Regime context failed for backtest %s: %s", as_of_date, e)
        regime_context = ""

    try:
        tax_context = _build_tax_context()
    except Exception:
        tax_context = ""

    memory = load_memory()

    content = (
        f"HISTORICAL DATE: {as_of_date}\n\n"
        f"TRIGGERING SIGNAL:\n{signal_context}\n\n"
        f"HISTORICAL MACRO SNAPSHOT:\n{macro_snapshot}\n\n"
        f"PORTFOLIO:\n{portfolio_context}"
    )
    if ticker_context:
        content += f"\n\n{ticker_context}"
    if regime_context:
        content += f"\n\n{regime_context}"
    if tax_context:
        content += f"\n\nGERMAN TAX CONTEXT:\n{tax_context}"
    if memory:
        content += f"\n\nAGENT MEMORY:\n{memory}"

    try:
        text = _call_claude(BACKTEST_SYSTEM_PROMPT, content)
    except Exception as e:
        logger.error("Backtest Claude call failed for %s: %s", as_of_date, e)
        return None

    if not text:
        logger.warning("Empty backtest recommendation for %s", as_of_date)
        return None

    confidence = _parse_confidence(text)
    run_at = datetime.utcnow().isoformat()

    pred_id = insert_backtest_prediction(
        as_of_date=as_of_date,
        run_at=run_at,
        signal_context=signal_context,
        recommendation_text=text,
        confidence=confidence,
    )
    logger.info(
        "Backtest prediction stored: id=%d, date=%s, confidence=%s",
        pred_id, as_of_date, confidence,
    )
    return pred_id


def _fetch_return_landscape(as_of_date: str, regime_label: str) -> dict[str, float]:
    """Return actual % returns since as_of_date for the full regime instrument universe.

    Uses yfinance with start= so we get real historical open-to-now performance.
    This is what makes evaluation meaningful: the agent is scored against ALL
    available instruments, not just the ones it already tracks.
    """
    import yfinance as yf

    tickers = get_regime_tickers(regime_label)
    # Also include a handful of benchmark / always-relevant instruments
    baseline = ["^GSPC", "^STOXX50E", "GLD", "TLT", "SLV", "TIP", "XLE", "XLP"]
    all_tickers = list(dict.fromkeys(tickers + baseline))  # deduplicate, preserve order

    returns: dict[str, float] = {}
    for ticker in all_tickers:
        try:
            hist = yf.Ticker(ticker).history(start=as_of_date)
            if len(hist) < 2:
                continue
            start_p = hist["Close"].iloc[0]
            end_p = hist["Close"].iloc[-1]
            if start_p > 0:
                returns[ticker] = round((end_p - start_p) / start_p * 100, 1)
        except Exception:
            pass
    return returns


def _evaluate_one(pred: dict) -> dict | None:
    """Score one backtest prediction against actual market outcomes,
    including the full regime return landscape for counterfactual analysis."""
    as_of_date = pred["as_of_date"]

    # Macro changes (for context on whether the thesis played out)
    price_changes = _get_price_changes_since(as_of_date)
    macro_changes = _get_macro_changes_since(as_of_date)

    if not price_changes and not macro_changes:
        logger.debug("No market data to evaluate backtest id=%d (%s)", pred["id"], as_of_date)
        return None

    # Determine the regime at backtest date for broad instrument fetch
    try:
        all_data_then = analyze_all(as_of_date=as_of_date)
        regime_then = macro_cycle_label(all_data_then) if all_data_then else ""
    except Exception:
        regime_then = ""

    # Broad return landscape — what was actually available and what it returned
    landscape: dict[str, float] = {}
    if regime_then:
        try:
            landscape = _fetch_return_landscape(as_of_date, regime_then)
        except Exception as e:
            logger.warning("Return landscape fetch failed for %s: %s", as_of_date, e)

    price_lines = [
        f"  {t}: {pct:+.1f}%"
        for t, pct in sorted(price_changes.items(), key=lambda x: abs(x[1]), reverse=True)
    ]
    macro_lines = [
        f"  {code}: {v['then']:.3f} → {v['now']:.3f} (Δ{v['delta']:+.4f})"
        for code, v in sorted(macro_changes.items())
        if abs(v["delta"]) > 0.001
    ]
    landscape_lines = [
        f"  {t}: {pct:+.1f}%"
        for t, pct in sorted(landscape.items(), key=lambda x: x[1], reverse=True)
    ] if landscape else ["  (unavailable)"]

    eval_content = (
        f"Backtest date: {as_of_date}  |  Macro regime then: {regime_then}\n"
        f"Confidence at time: [{pred.get('confidence','?')}]\n\n"
        f"BACKTEST RECOMMENDATION:\n{pred['recommendation_text'][:1500]}\n\n"
        f"RETURN LANDSCAPE since {as_of_date} (all regime-relevant instruments):\n"
        + "\n".join(landscape_lines)
        + "\n\nPORTFOLIO PRICE CHANGES since {as_of_date}:\n".format(as_of_date=as_of_date)
        + ("\n".join(price_lines) if price_lines else "  (no price data)")
        + "\n\nMACRO CHANGES since that date:\n"
        + ("\n".join(macro_lines) if macro_lines else "  (no meaningful macro changes)")
    )

    try:
        client = anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=400,
            system=BACKTEST_EVAL_PROMPT,
            messages=[{"role": "user", "content": eval_content}],
        )
        outcome_note = response.content[0].text.strip()
    except Exception as e:
        logger.error("Backtest eval Claude call failed for id=%d: %s", pred["id"], e)
        return None

    first_word = outcome_note.split()[0].upper() if outcome_note else ""
    if first_word == "CORRECT":
        outcome_correct = 1
    elif first_word == "WRONG":
        outcome_correct = -1
    else:
        outcome_correct = 0  # MIXED or ambiguous

    return {
        "id": pred["id"],
        "as_of_date": as_of_date,
        "confidence": pred.get("confidence", "?"),
        "recommendation_text": pred["recommendation_text"],
        "outcome_note": outcome_note,
        "outcome_correct": outcome_correct,
    }


def evaluate_pending_backtests(min_age_days: int = 90) -> list[dict]:
    """Score backtest predictions that have enough elapsed time for a real outcome.

    Caps at 5 evaluations per call to limit API spend.
    Returns evaluated dicts (id, as_of_date, outcome_note, outcome_correct).
    """
    pending = get_pending_backtest_evaluations(min_age_days=min_age_days)
    if not pending:
        logger.info("No pending backtest evaluations (min_age=%d days)", min_age_days)
        return []

    logger.info("Evaluating %d backtest prediction(s)", min(len(pending), 5))
    results = []
    now = datetime.utcnow().isoformat()

    for pred in pending[:5]:
        result = _evaluate_one(pred)
        if result:
            update_backtest_outcome(
                prediction_id=result["id"],
                outcome_note=result["outcome_note"],
                outcome_correct=result["outcome_correct"],
                evaluated_at=now,
            )
            results.append(result)
            verdict = (
                "CORRECT" if result["outcome_correct"] == 1
                else "WRONG" if result["outcome_correct"] == -1
                else "MIXED"
            )
            logger.info(
                "Backtest id=%d (%s): %s — %s",
                result["id"], result["as_of_date"], verdict,
                result["outcome_note"][:80],
            )

    return results


def backtest_score_summary() -> dict:
    """Return accuracy stats across all evaluated backtest predictions."""
    rows = get_evaluated_backtests(limit=100)
    if not rows:
        return {"total": 0, "correct": 0, "mixed": 0, "wrong": 0, "accuracy_pct": None}

    correct = sum(1 for r in rows if r["outcome_correct"] == 1)
    wrong = sum(1 for r in rows if r["outcome_correct"] == -1)
    mixed = sum(1 for r in rows if r["outcome_correct"] == 0)
    total = len(rows)

    return {
        "total": total,
        "correct": correct,
        "mixed": mixed,
        "wrong": wrong,
        "accuracy_pct": round(correct / total * 100, 1) if total > 0 else None,
    }
