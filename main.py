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
from analysis.indicators import get_breached_thresholds
from analysis.filing_analyzer import analyze_filing, analyze_central_bank_minutes
from analysis.policy_analyzer import analyze_policy_event
from output.recommendations import on_threshold_breach, on_filing_signal, on_policy_signal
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

    # 3. Check all thresholds → recommendations
    try:
        breaches = get_breached_thresholds()
        for breach in breaches:
            on_threshold_breach(breach)
            logger.info("Threshold breach: %s = %s", breach["code"], breach["latest_value"])
    except Exception as e:
        logger.error("Threshold check failed: %s", e)

    # 4. EDGAR filings → recommendations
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

    # 2. RSS policy feeds → recommendations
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
                    on_policy_signal(event, analysis)

        logger.info("Policy feeds: %d new events", len(new_events))
    except Exception as e:
        logger.error("Policy feed fetch failed: %s", e)

    # 3. Central bank minutes → recommendations
    try:
        cb = CentralBankCollector()
        new_docs = cb.check_all()
        for doc in new_docs:
            if doc.get("raw_text"):
                analysis = analyze_central_bank_minutes(
                    doc["url"], doc["source"], doc["raw_text"],
                )
                if analysis:
                    on_policy_signal(doc, analysis)
        logger.info("Central bank: %d new documents", len(new_docs))
    except Exception as e:
        logger.error("Central bank check failed: %s", e)

    logger.info("=== 24-HOUR TASK END ===")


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
    elif task == "all":
        task_6h()
        task_24h()
    else:
        print(f"Unknown task: {task}. Use: 6h, 24h, health, all")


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

    # Default: run scheduler
    run_scheduler()


if __name__ == "__main__":
    main()
