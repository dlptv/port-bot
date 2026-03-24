"""
Portfolio Intelligence Agent — Main orchestrator.

Schedule:
- Every 6 hours: FRED indicators, Yahoo prices, thresholds, EDGAR filings
- Every 24 hours: ECB indicators, RSS feeds, central bank minutes, Claude analysis
"""

import os
import sys
import logging
import argparse
import threading
from datetime import datetime, timedelta

import schedule
import time

from dotenv import load_dotenv

# Load .env before any module that reads env vars
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

from storage.db import init_db, get_last_successful_fetch
from collectors.fred import FREDCollector
from collectors.ecb import ECBCollector
from collectors.prices import PricesCollector
from collectors.edgar import EDGARCollector
from collectors.policy import PolicyCollector
from collectors.central_bank import CentralBankCollector
from collectors.search import fetch_6h_news, fetch_24h_news
from collectors.earnings_calendar import check_upcoming_earnings
from analysis.indicators import get_breached_thresholds
from analysis.filing_analyzer import analyze_filing, analyze_central_bank_minutes
from analysis.policy_analyzer import analyze_policy_event
from output.recommendations import (
    on_threshold_breach, on_filing_signal, on_policy_signal,
    on_threshold_batch, on_policy_batch, on_earnings_preview,
)
from utils.telegram import send_message as tg_send, resolve_chat_id, poll_updates
from bot.handler import handle_portfolio_update

# ----- Logging setup -----
LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(LOG_DIR, "agent.log")),
    ],
)
logger = logging.getLogger("portfolio-agent")


# ----- Task functions -----

def task_6h():
    """Run every 6 hours: FRED, prices, thresholds, EDGAR."""
    logger.info("=== 6-HOUR TASK START ===")

    # 1. FRED indicators
    try:
        fred = FREDCollector()
        fred.fetch_all()
        logger.info("FRED fetch complete")
    except Exception as e:
        logger.error("FRED fetch failed: %s", e)

    # 2. Yahoo Finance prices
    try:
        prices = PricesCollector()
        prices.fetch_all()
        logger.info("Prices fetch complete")

        # Check FX shock — wrap as synthetic threshold breach
        fx_shock = prices.check_fx_shock()
        if fx_shock:
            on_threshold_breach({
                "code": "EURUSD_FX",
                "name": f"EUR/USD FX Shock ({fx_shock['direction']})",
                "latest_value": fx_shock["current"],
                "threshold_value": fx_shock["previous"],
                "threshold_type": "above" if fx_shock["direction"] == "EUR strengthening" else "below",
                "threshold_breached": True,
                "latest_date": datetime.utcnow().strftime("%Y-%m-%d"),
                "context": (
                    f"EUR/USD moved {fx_shock['change_pct']}% in 24h "
                    f"(was {fx_shock['previous']}, now {fx_shock['current']})"
                ),
                "direction": fx_shock["direction"],
                "acceleration": "unknown",
            })

    except Exception as e:
        logger.error("Prices fetch failed: %s", e)

    # 3. Check all thresholds → batch recommendation (one message for all breaches)
    try:
        breaches = get_breached_thresholds()
        if breaches:
            logger.info(
                "Threshold breaches: %s",
                ", ".join(f"{b['code']}={b['latest_value']}" for b in breaches),
            )
            on_threshold_batch(breaches)
    except Exception as e:
        logger.error("Threshold check failed: %s", e)

    # 4. Web search news → policy analysis → batch recommendation (one message per run)
    try:
        search_events = fetch_6h_news()
        policy_candidates = []
        for event in search_events:
            if event.get("raw_text"):
                analysis = analyze_policy_event(
                    event["url"], event["title"],
                    event["source"], event["raw_text"],
                )
                if analysis:
                    policy_candidates.append((event, analysis))
        if policy_candidates:
            on_policy_batch(policy_candidates)
        logger.info("Search news: %d new events, %d passed gate", len(search_events), len(policy_candidates))
    except Exception as e:
        logger.error("Search news fetch failed: %s", e)

    # 5. EDGAR filings → recommendations
    try:
        edgar = EDGARCollector()
        new_filings = edgar.process_new_filings()
        for filing in new_filings:
            analysis = None
            if filing.get("raw_text"):
                analysis = analyze_filing(
                    filing["accession_number"],
                    filing["filing_type"],
                    filing["raw_text"],
                )
            on_filing_signal(filing, analysis)
            logger.info("New filing: %s %s", filing["ticker"], filing["filing_type"])
    except Exception as e:
        logger.error("EDGAR fetch failed: %s", e)

    # 6. Upcoming earnings preview (fires 0–5 days before AMZN earnings)
    try:
        for event in check_upcoming_earnings(lookahead_days=5):
            on_earnings_preview(event)
            logger.info(
                "Earnings preview: %s in %d day(s)", event["ticker"], event["days_away"]
            )
    except Exception as e:
        logger.error("Earnings calendar check failed: %s", e)

    logger.info("=== 6-HOUR TASK END ===")


def task_24h():
    """Run every 24 hours: ECB, RSS feeds, central bank minutes."""
    logger.info("=== 24-HOUR TASK START ===")

    # 1. ECB indicators
    try:
        ecb = ECBCollector()
        ecb.fetch_all()
        ecb_breaches = ecb.check_thresholds()
        for breach in ecb_breaches:
            on_threshold_breach(breach)
        logger.info("ECB fetch complete")
    except Exception as e:
        logger.error("ECB fetch failed: %s", e)

    # 2. RSS policy feeds + 24h search + central bank → all batched into one message
    policy_candidates = []

    try:
        policy = PolicyCollector()
        new_events = policy.fetch_all_feeds()
        for event in new_events:
            full_text = policy.fetch_full_text(event["url"])
            if full_text:
                analysis = analyze_policy_event(
                    event["url"], event["title"],
                    event["source"], full_text,
                )
                if analysis:
                    policy_candidates.append((event, analysis))
        logger.info("Policy feeds: %d new events", len(new_events))
    except Exception as e:
        logger.error("Policy feed fetch failed: %s", e)

    try:
        search_events = fetch_24h_news()
        for event in search_events:
            if event.get("raw_text"):
                analysis = analyze_policy_event(
                    event["url"], event["title"],
                    event["source"], event["raw_text"],
                )
                if analysis:
                    policy_candidates.append((event, analysis))
        logger.info("24h search news: %d new events", len(search_events))
    except Exception as e:
        logger.error("24h search news failed: %s", e)

    try:
        cb = CentralBankCollector()
        new_docs = cb.check_all()
        for doc in new_docs:
            if doc.get("raw_text"):
                analysis = analyze_central_bank_minutes(
                    doc["url"], doc["source"], doc["raw_text"],
                )
                if analysis:
                    policy_candidates.append((doc, analysis))
        logger.info("Central bank: %d new documents", len(new_docs))
    except Exception as e:
        logger.error("Central bank check failed: %s", e)

    if policy_candidates:
        try:
            on_policy_batch(policy_candidates)
            logger.info("24h policy batch: %d candidates submitted", len(policy_candidates))
        except Exception as e:
            logger.error("24h policy batch failed: %s", e)

    logger.info("=== 24-HOUR TASK END ===")


def task_retrospective():
    """Weekly self-improvement: evaluate past recommendations vs actual market outcome."""
    logger.info("=== RETROSPECTIVE TASK START ===")
    try:
        from analysis.retrospective import run_retrospective
        from memory.agent_memory import append_track_record
        outcomes = run_retrospective()
        if outcomes:
            append_track_record(outcomes)
            logger.info("Retrospective complete: %d outcome(s) evaluated", len(outcomes))
        else:
            logger.info("Retrospective: nothing to evaluate this week")
    except Exception as e:
        logger.error("Retrospective task failed: %s", e)
    logger.info("=== RETROSPECTIVE TASK END ===")


def health_check():
    """Check if agent is working. Alert if no fetch in 24 hours."""
    last_fetch = get_last_successful_fetch()
    if not last_fetch:
        return

    try:
        last_dt = datetime.fromisoformat(last_fetch)
        if datetime.utcnow() - last_dt > timedelta(hours=24):
            tg_send(
                "🚨 <b>Portfolio Agent may be down</b>\n\n"
                "No successful data fetch in the last 24 hours.\n"
                f"Last fetch: {last_fetch}"
            )
            logger.critical("No data fetch in 24 hours. Health check alert sent.")
    except Exception as e:
        logger.error("Health check failed: %s", e)


# ----- CLI -----

def run_once(task: str):
    """Run a single task for testing."""
    if task == "6h":
        task_6h()
    elif task == "24h":
        task_24h()
    elif task == "health":
        health_check()
    elif task == "retro":
        task_retrospective()
    elif task == "all":
        task_6h()
        task_24h()
    else:
        print(f"Unknown task: {task}. Use: 6h, 24h, health, retro, all")


def start_bot():
    """Start the Telegram bot polling loop in a daemon thread."""
    bot_thread = threading.Thread(
        target=poll_updates,
        args=(handle_portfolio_update,),
        daemon=True,
        name="tg-bot-poll",
    )
    bot_thread.start()
    logger.info("Telegram bot polling thread started")
    return bot_thread


def run_scheduler():
    """Run the persistent scheduler."""
    logger.info("Starting Portfolio Intelligence Agent scheduler")

    # Start bot polling in background
    start_bot()

    # Schedule tasks
    schedule.every(6).hours.do(task_6h)
    schedule.every().day.at("06:00").do(task_24h)
    schedule.every(12).hours.do(health_check)
    schedule.every().sunday.at("08:00").do(task_retrospective)

    # Run 6h task immediately on startup
    task_6h()

    while True:
        schedule.run_pending()
        time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description="Portfolio Intelligence Agent")
    parser.add_argument(
        "--run", type=str, default=None,
        help="Run a single task: 6h, 24h, health, all",
    )
    parser.add_argument(
        "--init-db", action="store_true",
        help="Initialize the database only",
    )
    parser.add_argument(
        "--tg-setup", action="store_true",
        help="Resolve Telegram chat_id (send /start to @tgf94_bot first)",
    )
    parser.add_argument(
        "--bot-only", action="store_true",
        help="Run only the Telegram bot (no scheduler), for testing portfolio updates",
    )
    parser.add_argument(
        "--backtest", type=str, default=None, metavar="YYYY-MM-DD",
        help="Run a historical backtest for the given date and store the prediction",
    )
    parser.add_argument(
        "--backtest-eval", action="store_true",
        help="Score pending backtest predictions (≥90 days old) and update agent memory",
    )
    parser.add_argument(
        "--backtest-score", action="store_true",
        help="Print accuracy summary across all evaluated backtest predictions",
    )
    parser.add_argument(
        "--backfill", action="store_true",
        help="Backfill DB with 5+ years of historical data (FRED, ECB, prices)",
    )
    parser.add_argument(
        "--backfill-from", type=str, default="2019-01-01", metavar="YYYY-MM-DD",
        help="Start date for backfill (default: 2019-01-01)",
    )

    args = parser.parse_args()

    # Always initialize DB
    init_db()

    if args.init_db:
        print("Database initialized.")
        return

    if args.tg_setup:
        chat_id = resolve_chat_id()
        if chat_id:
            print(f"Chat ID resolved: {chat_id}")
            tg_send("✅ Portfolio Intelligence Agent connected.")
            print("Test message sent.")
        else:
            print("Failed. Send /start to the bot first, then retry.")
        return

    if args.bot_only:
        logger.info("Running in bot-only mode (no scheduler)")
        bot_thread = start_bot()
        try:
            bot_thread.join()
        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
        return

    if args.run:
        run_once(args.run)
        return

    if args.backtest:
        from analysis.backtest import run_backtest
        pred_id = run_backtest(args.backtest)
        if pred_id:
            print(
                f"Backtest stored (id={pred_id}, date={args.backtest}). "
                f"Run --backtest-eval once ≥90 days have passed to score it."
            )
        else:
            print("Backtest failed — no data available for that date or API error. Check logs.")
        return

    if args.backtest_eval:
        from analysis.backtest import evaluate_pending_backtests
        from memory.agent_memory import append_backtest_lessons
        evaluations = evaluate_pending_backtests()
        if evaluations:
            append_backtest_lessons(evaluations)
            correct = sum(1 for e in evaluations if e["outcome_correct"] == 1)
            wrong = sum(1 for e in evaluations if e["outcome_correct"] == -1)
            mixed = len(evaluations) - correct - wrong
            print(
                f"Evaluated {len(evaluations)} backtest(s): "
                f"{correct} correct, {mixed} mixed, {wrong} wrong. "
                f"Lessons written to agent_memory.md."
            )
        else:
            print("No backtest predictions ready to evaluate (need ≥90 days of outcome data).")
        return

    if args.backfill:
        from collectors.backfill import run_full_backfill
        summary = run_full_backfill(start_date=args.backfill_from)
        print(
            f"Backfill complete: "
            f"FRED={summary['fred']:,} ECB={summary['ecb']:,} "
            f"prices={summary['prices']:,} total={summary['total']:,} observations"
        )
        return

    if args.backtest_score:
        from analysis.backtest import backtest_score_summary
        s = backtest_score_summary()
        if s["total"] == 0:
            print("No evaluated backtest predictions yet.")
        else:
            print(
                f"Backtest accuracy: {s['correct']}/{s['total']} correct "
                f"({s['accuracy_pct']}%), {s['mixed']} mixed, {s['wrong']} wrong."
            )
        return

    # Default: run scheduler
    run_scheduler()


if __name__ == "__main__":
    main()
