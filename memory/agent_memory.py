"""
Agent memory — a curated markdown file injected into every Claude prompt.

Written after each successful recommendation. Keeps the agent aware of:
- Current macro regime and which indicators are stressed
- How key indicators have moved over the past 6 months (trajectory)
- The last 5 recommendations (to avoid repeating the same advice)
- Standing portfolio notes (AMZN position, cash level)

Design principle: small enough to not bloat context (~350 tokens), always
current, structured for direct prompt injection.
"""

import logging
import os
from datetime import datetime, timedelta

import anthropic

from analysis.indicators import analyze_all, macro_cycle_label
from storage.db import get_indicator_history, get_all_holdings

logger = logging.getLogger(__name__)

MEMORY_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "agent_memory.md")

_BEDROCK_REGION = os.getenv("BEDROCK_REGION", "eu-central-1")
_CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "eu.anthropic.claude-opus-4-6-v1")

_BACKTEST_LESSONS_PROMPT = """You are analyzing backtest evaluations for a portfolio recommendation agent.

Each entry shows: the date analyzed, the recommendation made, and whether it was
CORRECT / MIXED / WRONG with an explanation.

Identify 3–5 actionable patterns, for example:
- Which indicator conditions led to correct calls vs. wrong calls?
- Any systematic bias (over-cautious, missed reversals, wrong on currency moves)?
- Concrete rule adjustments that would improve future recommendations

Format: bullet points, each starting with "• ", each under 35 words.
Be specific. Name indicators, thresholds, or asset classes where possible."""

# Indicators to track trajectory for — highest signal-to-noise for this portfolio
TRAJECTORY_INDICATORS = [
    ("SAHMREALTIME", "Sahm Rule"),
    ("UMCSENT",      "Consumer Sentiment"),
    ("NFCI",         "Financial Conditions"),
    ("T10Y2Y",       "Yield Curve (10Y-2Y)"),
    ("UNRATE",       "Unemployment Rate"),
    ("RECPROUSM156N","Recession Probability"),
]


def load_memory() -> str:
    """Return current memory file contents, or empty string if not yet created."""
    try:
        with open(MEMORY_PATH, "r") as f:
            return f.read()
    except FileNotFoundError:
        return ""
    except Exception as e:
        logger.warning("Could not load agent memory: %s", e)
        return ""


def _trajectory_line(code: str, label: str) -> str | None:
    """Return a compact oldest→newest trajectory string for one indicator.

    Samples 4 evenly-spaced points across a 6-month window so the line is
    meaningful regardless of indicator frequency (daily / weekly / monthly).
    """
    rows = get_indicator_history(code, limit=200)
    if not rows or len(rows) < 2:
        return None

    cutoff = (datetime.utcnow() - timedelta(days=180)).strftime("%Y-%m-%d")
    window = [r for r in rows if r["date"] >= cutoff]
    if len(window) < 2:
        window = rows  # fall back to whatever is available

    # Sample 4 indices spread across the window (window is DESC: 0=newest, -1=oldest)
    n = len(window)
    if n >= 4:
        raw_indices = [0, n // 3, (2 * n) // 3, n - 1]
    else:
        raw_indices = list(range(n))

    # Deduplicate and build oldest→newest
    seen: set[str] = set()
    sampled = []
    for i in sorted(set(raw_indices), reverse=True):   # reverse = oldest first
        d = window[i]["date"]
        if d not in seen:
            seen.add(d)
            sampled.append(window[i])

    vals = " → ".join(f"{r['value']:.2f}" for r in sampled)
    latest_date = rows[0]["date"]
    return f"- {label} ({code}): {vals}  [latest: {latest_date}]"


def update_memory(recent_recs: list[dict]) -> None:
    """Rewrite the agent memory file. Call after every successful recommendation send.

    recent_recs: list of recommendation dicts from get_last_recommendations()
    """
    try:
        now = datetime.utcnow().strftime("%Y-%m-%dT%H:%M")
        all_data = analyze_all()
        cycle = macro_cycle_label(all_data) if all_data else "Unknown"

        lines: list[str] = [f"# Agent Memory — last updated {now} UTC", ""]

        # ── Macro Regime ────────────────────────────────────────────────────
        lines += [f"## Macro Regime", f"Current cycle: **{cycle}**"]

        breached = [
            f"  - {d['name']} ({c}): {d['latest_value']} "
            f"[{d['threshold_type']} {d['threshold_value']}]"
            for c, d in all_data.items() if d.get("threshold_breached")
        ]
        watched = [
            f"  - {d['name']} ({c}): {d['latest_value']} "
            f"[approaching {d['threshold_value']}]"
            for c, d in all_data.items()
            if d.get("near_threshold") and not d.get("threshold_breached")
        ]
        if breached:
            lines.append("Breached:")
            lines.extend(breached)
        if watched:
            lines.append("Watch zone:")
            lines.extend(watched)
        lines.append("")

        # ── Key Indicator Trajectories ───────────────────────────────────────
        lines.append("## Key Indicator Trajectories (oldest → newest, 6-month window)")
        for code, label in TRAJECTORY_INDICATORS:
            traj = _trajectory_line(code, label)
            if traj:
                lines.append(traj)
        lines.append("")

        # ── Recent Recommendation Log ────────────────────────────────────────
        lines.append("## Recent Recommendation Log (newest first)")
        for rec in recent_recs[:5]:
            date = rec.get("created_at", "")[:16]
            sig = rec.get("signal_type", "?")
            conf = rec.get("confidence", "?")
            preview = rec.get("recommendation_text", "").replace("\n", " ")[:110]
            lines.append(f"- {date} | {sig} | [{conf}] | {preview}…")
        if not recent_recs:
            lines.append("- (none yet)")
        lines.append("")

        # ── Standing Portfolio Notes ─────────────────────────────────────────
        lines.append("## Standing Portfolio Notes")
        try:
            amzn = get_indicator_history("PRICE_AMZN", limit=252)
            if amzn:
                cur = amzn[0]["value"]
                high = max(r["value"] for r in amzn)
                pct = round((cur - high) / high * 100, 1)
                tag = "near high — trim likely taxable" if pct > -15 else "off high — TLH candidate"
                lines.append(f"- AMZN: ${cur:.0f} ({pct:+.1f}% vs 52w high ${high:.0f}) — {tag}")
        except Exception:
            pass
        try:
            holdings = get_all_holdings()
            cash = next((h for h in holdings if h.get("type") == "cash"), None)
            if cash:
                lines.append(
                    f"- Cash: €{cash['value_eur']:,.0f} ({cash.get('allocation_pct', 0):.0f}%) — uninvested"
                )
        except Exception:
            pass
        lines.append("")

        content = "\n".join(lines)
        os.makedirs(os.path.dirname(MEMORY_PATH), exist_ok=True)
        with open(MEMORY_PATH, "w") as f:
            f.write(content)
        logger.info("Agent memory updated (%d chars)", len(content))

    except Exception as e:
        logger.warning("Failed to update agent memory: %s", e)


def append_backtest_lessons(evaluations: list[dict]) -> None:
    """Distill patterns from backtest evaluations into ## Backtest Lessons.

    Calls Claude to extract systematic biases and rules from the scored
    predictions, then writes them into agent_memory.md. Because load_memory()
    is injected into every live recommendation prompt, this closes the RLHF loop:
    lessons learned from history automatically inform future live calls.

    evaluations: list of dicts with keys:
        id, as_of_date, confidence, recommendation_text,
        outcome_note, outcome_correct (1=correct, 0=mixed, -1=wrong)
    """
    if not evaluations:
        return

    # Build summary for Claude to reason over
    summary_lines = []
    for ev in evaluations:
        verdict = (
            "CORRECT" if ev["outcome_correct"] == 1
            else "WRONG" if ev["outcome_correct"] == -1
            else "MIXED"
        )
        summary_lines.append(
            f"Date: {ev['as_of_date']} | Confidence: [{ev['confidence']}] | {verdict}\n"
            f"Recommendation: {ev['recommendation_text'][:400]}\n"
            f"Outcome: {ev['outcome_note'][:250]}"
        )

    content = "Backtest evaluations to analyze:\n\n" + "\n\n---\n\n".join(summary_lines)

    try:
        client = anthropic.AnthropicBedrock(aws_region=_BEDROCK_REGION)
        response = client.messages.create(
            model=_CLAUDE_MODEL,
            max_tokens=500,
            system=_BACKTEST_LESSONS_PROMPT,
            messages=[{"role": "user", "content": content}],
        )
        lessons_text = response.content[0].text.strip()
    except Exception as e:
        logger.warning("Claude lessons call failed — using raw outcomes: %s", e)
        lines = []
        for ev in evaluations:
            verdict = (
                "CORRECT" if ev["outcome_correct"] == 1
                else "WRONG" if ev["outcome_correct"] == -1
                else "MIXED"
            )
            lines.append(
                f"• {ev['as_of_date']} [{ev['confidence']}] {verdict}: "
                f"{ev['outcome_note'][:120]}"
            )
        lessons_text = "\n".join(lines)

    try:
        current = load_memory()
        marker = "\n## Backtest Lessons"
        if marker in current:
            current = current[: current.index(marker)]

        correct = sum(1 for e in evaluations if e["outcome_correct"] == 1)
        wrong = sum(1 for e in evaluations if e["outcome_correct"] == -1)
        mixed = len(evaluations) - correct - wrong
        score_line = (
            f"_{len(evaluations)} evaluation(s): {correct} correct, "
            f"{mixed} mixed, {wrong} wrong — "
            f"updated {datetime.utcnow().strftime('%Y-%m-%dT%H:%M')} UTC_"
        )

        section = (
            "\n\n## Backtest Lessons\n"
            f"{score_line}\n\n"
            f"{lessons_text}\n"
        )

        os.makedirs(os.path.dirname(MEMORY_PATH), exist_ok=True)
        with open(MEMORY_PATH, "w") as f:
            f.write(current.rstrip() + section)
        logger.info(
            "Backtest lessons written to agent memory (%d evaluations)", len(evaluations)
        )
    except Exception as e:
        logger.warning("Failed to write backtest lessons: %s", e)


def append_track_record(outcomes: list[dict]) -> None:
    """Append or replace the ## Track Record section in agent_memory.md.

    outcomes: list of {id, date, signal_type, confidence, outcome_note}
    Call after run_retrospective() returns results.
    """
    if not outcomes:
        return
    try:
        current = load_memory()
        marker = "\n## Track Record"
        if marker in current:
            current = current[: current.index(marker)]

        lines = ["\n## Track Record (last retrospective)"]
        for o in outcomes[:5]:
            note_preview = o["outcome_note"].replace("\n", " ")[:160]
            lines.append(
                f"- {o['date']} | {o['signal_type']} | [{o['confidence']}] | {note_preview}"
            )

        content = current.rstrip() + "\n" + "\n".join(lines) + "\n"
        os.makedirs(os.path.dirname(MEMORY_PATH), exist_ok=True)
        with open(MEMORY_PATH, "w") as f:
            f.write(content)
        logger.info("Track record updated with %d outcome(s)", len(outcomes))
    except Exception as e:
        logger.warning("Failed to write track record: %s", e)
