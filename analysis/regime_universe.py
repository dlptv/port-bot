"""
Macro-regime-aware instrument universe.

Maps each macro cycle phase to a curated set of instruments that are
genuinely relevant for portfolio action in that regime. Injected into the
recommendation prompt so the agent can consider 8-12 real alternatives
instead of only the 3 items on the investor's personal watchlist.

Covers all 6 labels returned by macro_cycle_label():
  Expansion | Late Cycle / Caution | Stress / Risk-Off |
  Stagflation | Contraction / Recession Risk

Each entry: (ticker, name, regime_rationale)
"""

import logging
from analysis.ticker_enricher import (
    _build_summary_from_db,
    _compute_momentum,
    _format_ticker_block,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Universe definition
# ---------------------------------------------------------------------------

REGIME_INSTRUMENTS: dict[str, list[tuple[str, str, str]]] = {

    "Expansion": [
        ("NVDA",   "NVIDIA Corporation",
         "AI/data-center infrastructure play; highest beta to capex expansion"),
        ("SMH",    "VanEck Semiconductor ETF",
         "Broad semiconductor leverage; outperforms in strong growth phase"),
        ("VGT",    "Vanguard Information Technology ETF",
         "Tech sector leadership; lower single-name risk than NVDA alone"),
        ("IWM",    "iShares Russell 2000 ETF",
         "Small-caps outperform in early-to-mid expansion when credit is loose"),
        ("EEM",    "iShares MSCI Emerging Markets ETF",
         "EM equity benefits from weak USD and synchronized global growth"),
        ("VEA",    "Vanguard FTSE Developed Markets ETF",
         "Developed ex-US diversification; cheaper valuations than S&P"),
        ("XLI",    "Industrial Select Sector SPDR",
         "Cyclical industrials — direct GDP beta in expansion"),
        ("XLF",    "Financial Select Sector SPDR",
         "Banks and financials benefit from steepening yield curve + loan growth"),
        ("VNQ",    "Vanguard Real Estate ETF",
         "REITs benefit from moderate rates + economic activity"),
    ],

    "Late Cycle / Caution": [
        ("PPFB.DE","Xetra Physical Gold (EUR)",
         "Build hedge before cycle turn is priced in; gold leads equities in transition"),
        ("VGLT",   "Vanguard Long-Term Treasury ETF",
         "Begin adding duration ahead of Fed pivot; entry point improves as rates peak"),
        ("SLV",    "iShares Silver Trust",
         "Precious metals hedge; often leads gold at regime transitions"),
        ("XLP",    "Consumer Staples Select Sector SPDR",
         "Rotate from cyclicals to defensives; stable cashflows through slowdown"),
        ("XLU",    "Utilities Select Sector SPDR",
         "Bond proxy; outperforms when growth slows and rates top out"),
        ("DBMF",   "iMGP DBi Managed Futures Strategy ETF",
         "Trend-following; historically positive when regimes shift directionally"),
        ("EWJ",    "iShares MSCI Japan ETF",
         "Different cycle timing; yen often strengthens in global risk-off"),
        ("VYM",    "Vanguard High Dividend Yield ETF",
         "Quality dividend names preserve capital and income in late cycle"),
        ("TIP",    "iShares TIPS Bond ETF",
         "Inflation protection as late-cycle price pressures persist"),
    ],

    "Stress / Risk-Off": [
        ("PPFB.DE","Xetra Physical Gold (EUR)",
         "Classic safe haven in financial stress; benefits from real rate compression"),
        ("SLV",    "iShares Silver Trust",
         "Precious metals under broad risk-off; higher beta than gold"),
        ("VGLT",   "Vanguard Long-Term Treasury ETF",
         "Flight-to-quality bid; duration rallies as yields fall in risk-off"),
        ("EUNA.DE","iShares Core EUR Govt Bond UCITS ETF",
         "EUR government bonds with ECB backstop; home-currency hedge"),
        ("XLP",    "Consumer Staples Select Sector SPDR",
         "Defensive equity; reduces portfolio drawdown in risk-off"),
        ("XLU",    "Utilities Select Sector SPDR",
         "Regulated cashflows hold in volatility; dividend cushion"),
        ("DBMF",   "iMGP DBi Managed Futures Strategy ETF",
         "Trend-following excels in sustained, directional stress regimes"),
        ("BIL",    "SPDR Bloomberg 1-3 Month T-Bill ETF",
         "Capital preservation; park equity trim proceeds safely"),
        ("EWC",    "iShares MSCI Canada ETF",
         "Commodity-rich economy; C$ and equities track resource prices"),
    ],

    "Stagflation": [
        ("PPFB.DE","Xetra Physical Gold (EUR)",
         "Primary stagflation hedge: real rates negative, inflation expectations unanchored"),
        ("SLV",    "iShares Silver Trust",
         "Historically outperforms gold in late-cycle commodity rallies (+100-200%)"),
        ("TIP",    "iShares TIPS Bond ETF",
         "Inflation-linked bonds — direct CPI hedge with less volatility than commodities"),
        ("XLE",    "Energy Select Sector SPDR",
         "Supply-driven inflation lifts energy equities; oil benefits from stagflation cause"),
        ("PDBC",   "Invesco Optimum Yield Diversified Commodity Strategy No K-1",
         "Broad commodity exposure across energy, metals, agriculture"),
        ("DBMF",   "iMGP DBi Managed Futures Strategy ETF",
         "Trend-following with positive returns in inflationary trending regimes"),
        ("BRK-B",  "Berkshire Hathaway Class B",
         "Value-oriented; less multiple-compression risk than growth in stagflation"),
        ("EWC",    "iShares MSCI Canada ETF",
         "Commodity-rich economy; Canadian dollar and equities track resource prices"),
        ("IGLN.DE","iShares Physical Gold ETC (EUR)",
         "Alternative physical gold vehicle listed in EUR; avoids USD conversion"),
    ],

    "Contraction / Recession Risk": [
        ("VGLT",   "Vanguard Long-Term Treasury ETF",
         "Maximum duration in confirmed recession; Fed cutting aggressively"),
        ("TLT",    "iShares 20+ Year Treasury Bond ETF",
         "US long bonds during deep Fed-cutting cycle; highest duration sensitivity"),
        ("EUNA.DE","iShares Core EUR Govt Bond UCITS ETF",
         "EUR safe haven + ECB cutting cycle beneficiary"),
        ("PPFB.DE","Xetra Physical Gold (EUR)",
         "Safe haven; performs in deflationary bust when real rates fall"),
        ("XLP",    "Consumer Staples Select Sector SPDR",
         "Defensive equity; consumer staples hold through recessions"),
        ("XLU",    "Utilities Select Sector SPDR",
         "Regulated monopoly cashflows; bond-like in recession"),
        ("BIL",    "SPDR Bloomberg 1-3 Month T-Bill ETF",
         "Capital preservation while waiting for equity bottom"),
        ("VYM",    "Vanguard High Dividend Yield ETF",
         "Quality dividends + lower valuations; historical recession resilience"),
        ("IEF",    "iShares 7-10 Year Treasury Bond ETF",
         "Intermediate duration — less volatile than TLT while still rate-sensitive"),
    ],
}

# Partial-match aliases for regime label normalisation
_LABEL_MAP = [
    ("contraction",  "Contraction / Recession Risk"),
    ("recession",    "Contraction / Recession Risk"),
    ("stagflation",  "Stagflation"),
    ("stress",       "Stress / Risk-Off"),
    ("risk-off",     "Stress / Risk-Off"),
    ("late cycle",   "Late Cycle / Caution"),
    ("caution",      "Late Cycle / Caution"),
    ("expansion",    "Expansion"),
]


def resolve_regime(label: str) -> str | None:
    """Return the canonical regime key for a macro_cycle_label() output."""
    label_lower = label.lower()
    # Exact match first
    if label in REGIME_INSTRUMENTS:
        return label
    # Partial match
    for fragment, canonical in _LABEL_MAP:
        if fragment in label_lower:
            return canonical
    return None


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def build_regime_candidate_context(
    regime_label: str,
    exclude_tickers: set[str] | None = None,
    as_of_date: str | None = None,
    max_instruments: int = 7,
) -> str:
    """Return a formatted prompt block for regime-relevant instruments.

    regime_label:    output of macro_cycle_label()
    exclude_tickers: tickers already in portfolio or user watchlist (skip them)
    as_of_date:      if set, use DB-only historical prices (no live fetch, no news)
    max_instruments: cap to prevent prompt bloat

    Returns '' if no instruments can be resolved or enriched.
    """
    canonical = resolve_regime(regime_label)
    if not canonical:
        logger.debug("No regime universe mapped for label '%s'", regime_label)
        return ""

    candidates = REGIME_INSTRUMENTS[canonical]
    if exclude_tickers:
        candidates = [(t, n, r) for t, n, r in candidates if t not in exclude_tickers]

    blocks = []
    for ticker, name, rationale in candidates:
        if len(blocks) >= max_instruments:
            break
        try:
            if as_of_date:
                price_data = _build_summary_from_db(ticker, as_of_date=as_of_date)
            else:
                price_data = _build_summary_from_db(ticker)
                if not price_data:
                    # Not in DB yet — live fetch and store
                    from collectors.prices import PricesCollector
                    price_data = PricesCollector().fetch_ticker(ticker)

            if price_data:
                momentum = _compute_momentum(ticker, as_of_date=as_of_date)
                block = _format_ticker_block(ticker, price_data, momentum, [])
                block += f"\n  Regime rationale: {rationale}"
            else:
                block = f"{ticker} ({name})\n  Regime rationale: {rationale}\n  (No price data)"

            blocks.append(block)

        except Exception as e:
            logger.warning("Regime enrichment failed for %s: %s", ticker, e)
            blocks.append(
                f"{ticker} ({name})\n  Regime rationale: {rationale}\n  (Enrichment failed)"
            )

    if not blocks:
        return ""

    return (
        f"REGIME OPPORTUNITIES [{canonical}] — agent-identified alternatives beyond your watchlist:\n\n"
        + "\n\n".join(blocks)
    )


def get_regime_tickers(regime_label: str) -> list[str]:
    """Return just the tickers for a regime (used for evaluation broadening)."""
    canonical = resolve_regime(regime_label)
    if not canonical:
        return []
    return [t for t, _, _ in REGIME_INSTRUMENTS[canonical]]
