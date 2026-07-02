"""
Hidden Risk Overlap Finder -- main pipeline.

Usage:
    python main.py --tickers AAPL MSFT NVDA
"""

import argparse
import sys
from dotenv import load_dotenv

sys.path.insert(0, "src")

from edgar_fetch import get_latest_10k_text
from risk_extractor import get_risk_factors_text
from theme_extractor import extract_themes
from theme_compare import compare_themes
from price_correlation import get_price_correlation
from report import build_report


def run_pipeline(tickers: list[str]) -> str:
    tickers = [t.upper() for t in tickers]
    print(f"Running pipeline for: {', '.join(tickers)}\n")

    themes_by_ticker = {}
    for ticker in tickers:
        print(f"[{ticker}] Fetching latest 10-K from SEC EDGAR...")
        filing = get_latest_10k_text(ticker)

        print(f"[{ticker}] Extracting Risk Factors section...")
        risk_text = get_risk_factors_text(filing["raw_html"])

        print(f"[{ticker}] Summarizing risk themes with LLM...")
        themes = extract_themes(ticker, risk_text)
        themes_by_ticker[ticker] = themes
        print(f"[{ticker}] Found {len(themes)} themes\n")

    print("Comparing themes across companies...")
    matches = compare_themes(themes_by_ticker)
    print(f"Found {len(matches)} shared-risk matches\n")

    print("Pulling price correlation data...")
    corr_matrix = get_price_correlation(tickers)

    print("Building report...\n")
    report = build_report(matches, corr_matrix)
    return report


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Find hidden risk overlaps in a stock portfolio")
    parser.add_argument(
        "--tickers", nargs="+", required=True,
        help="Space-separated list of tickers, e.g. --tickers AAPL MSFT NVDA"
    )
    parser.add_argument(
        "--out", default="output/report.md",
        help="Where to save the markdown report (default: output/report.md)"
    )
    args = parser.parse_args()

    if len(args.tickers) < 2:
        print("Need at least 2 tickers to compare.")
        sys.exit(1)

    report = run_pipeline(args.tickers)

    with open(args.out, "w") as f:
        f.write(report)

    print(f"Report saved to {args.out}")
    print("\n" + "=" * 60)
    print(report)


if __name__ == "__main__":
    main()
