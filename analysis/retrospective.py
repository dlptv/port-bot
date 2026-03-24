"""
Weekly self-improvement: compare past recommendations to subsequent market performance.

Fetches sent recommendations from 7–28 days ago, computes price and macro indicator
changes since each recommendation date, then asks Claude for a concise outcome
assessment (2-3 sentences). Results feed the Track Record section of agent_memory.md.
"""

import logging
import os

import anthropic

from storage.db import get_connection, get_recommendations_for_retrospective

logger = logging.getLogger(__name__)

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")
BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")

RETROSPECTIVE_PROMPT = """You are reviewing the quality of a past investment recommendation.

You receive:
- The original recommendation text
- Price changes for tracked assets since the recommendation date
- Macro indicator changes over the same period

Write 2-3 sentences assessing:
1. Was the recommendation directionally correct?
2. What was the key driver of the actual outcome?
3. One concrete lesson if a notable pattern is visible.

Be candid: if it was wrong, say so clearly. If correct for wrong reasons, note that.
200 words maximum."""

# Key macro indicators to include in outcome context
_RETRO_INDICATORS = [
    "T10Y2Y", "UNRATE", "VIXCLS", "SAHMREALTIME",
    "NFCI", "FEDFUNDS", "CPIAUCSL", "BAMLH0A0HYM2", "RECPROUSM156N",
]


def _get_price_changes_since(rec_date: str) -> dict[str, float]:
    """Return % price change for every tracked PRICE_ series since rec_date."""
    conn = get_connection()
    try:
        tickers = conn.execute(
            "SELECT DISTINCT indicator_code FROM indicators WHERE indicator_code LIKE 'PRICE_%'"
        ).fetchall()

        changes: dict[str, float] = {}
        for row in tickers:
            code = row["indicator_code"]
            then_row = conn.execute(
                """SELECT value FROM indicators WHERE indicator_code = ? AND date <= ?
                   ORDER BY date DESC LIMIT 1""",
                (code, rec_date),
            ).fetchone()
            now_row = conn.execute(
                """SELECT value FROM indicators WHERE indicator_code = ?
                   ORDER BY date DESC LIMIT 1""",
                (code,),
            ).fetchone()
            if then_row and now_row and then_row["value"] > 0:
                pct = round(
                    (now_row["value"] - then_row["value"]) / then_row["value"] * 100, 1
                )
                changes[code.replace("PRICE_", "")] = pct
        return changes
    finally:
        conn.close()


def _get_macro_changes_since(rec_date: str) -> dict[str, dict]:
    """Return then/now/delta for key macro indicators since rec_date."""
    conn = get_connection()
    try:
        changes: dict[str, dict] = {}
        for code in _RETRO_INDICATORS:
            then_row = conn.execute(
                """SELECT value FROM indicators WHERE indicator_code = ? AND date <= ?
                   ORDER BY date DESC LIMIT 1""",
                (code, rec_date),
            ).fetchone()
            now_row = conn.execute(
                """SELECT value FROM indicators WHERE indicator_code = ?
                   ORDER BY date DESC LIMIT 1""",
                (code,),
            ).fetchone()
            if then_row and now_row:
                changes[code] = {
                    "then": then_row["value"],
                    "now": now_row["value"],
                    "delta": round(now_row["value"] - then_row["value"], 4),
                }
        return changes
    finally:
        conn.close()


def _evaluate_recommendation(rec: dict) -> str | None:
    """Ask Claude to evaluate one past recommendation. Returns note text or None."""
    rec_date = rec["created_at"][:10]

    price_changes = _get_price_changes_since(rec_date)
    macro_changes = _get_macro_changes_since(rec_date)

    if not price_changes and not macro_changes:
        logger.debug("Retrospective: no market data for rec %s (%s)", rec["id"], rec_date)
        return None

    price_lines = [
        f"  {t}: {pct:+.1f}%"
        for t, pct in sorted(price_changes.items(), key=lambda x: abs(x[1]), reverse=True)
    ]
    macro_lines = [
        f"  {code}: {v['then']:.3f} → {v['now']:.3f} (Δ{v['delta']:+.4f})"
        for code, v in sorted(macro_changes.items())
        if abs(v["delta"]) > 0.001
    ]

    content = (
        f"Recommendation date: {rec_date}\n"
        f"Signal type: {rec.get('signal_type', 'unknown')}\n"
        f"Confidence: [{rec.get('confidence', '?')}]\n\n"
        f"ORIGINAL RECOMMENDATION:\n{rec['recommendation_text'][:1500]}\n\n"
        f"PRICE CHANGES SINCE RECOMMENDATION:\n"
        + ("\n".join(price_lines) if price_lines else "  (no price data)")
        + "\n\nMACRO INDICATOR CHANGES SINCE RECOMMENDATION:\n"
        + ("\n".join(macro_lines) if macro_lines else "  (no meaningful macro changes)")
    )

    try:
        client = anthropic.AnthropicBedrock(aws_region=BEDROCK_REGION)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=350,
            system=RETROSPECTIVE_PROMPT,
            messages=[{"role": "user", "content": content}],
        )
        return response.content[0].text.strip()
    except Exception as e:
        logger.error("Retrospective Claude call failed for rec %s: %s", rec.get("id"), e)
        return None


def run_retrospective(min_age_days: int = 7, max_age_days: int = 28) -> list[dict]:
    """Evaluate past recommendations and return outcome notes.

    Returns list of dicts: {id, date, signal_type, confidence, outcome_note}
    Limits to 5 evaluations per run to avoid excessive API calls.
    """
    recs = get_recommendations_for_retrospective(min_age_days, max_age_days)
    if not recs:
        logger.info("Retrospective: no sent recommendations in %d–%d day window",
                    min_age_days, max_age_days)
        return []

    logger.info("Retrospective: evaluating %d recommendation(s)", min(len(recs), 5))
    outcomes: list[dict] = []

    for rec in recs[:5]:  # cap at 5 evaluations per run
        note = _evaluate_recommendation(rec)
        if note:
            outcomes.append({
                "id": rec["id"],
                "date": rec["created_at"][:10],
                "signal_type": rec.get("signal_type", "?"),
                "confidence": rec.get("confidence", "?"),
                "outcome_note": note,
            })
            logger.info("Retrospective: rec %s outcome — %s…", rec["id"], note[:80])

    return outcomes
