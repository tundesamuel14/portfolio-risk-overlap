"""
Fetches a company's latest 10-K filing from SEC EDGAR.

SEC EDGAR is free and requires no API key, but it DOES require every
request to include a descriptive User-Agent header identifying you
(this is SEC policy, not optional). Set SEC_USER_AGENT in your .env file.
"""

import os
import requests

SEC_BASE = "https://www.sec.gov"
SEC_DATA = "https://data.sec.gov"


def _headers():
    user_agent = os.getenv("SEC_USER_AGENT", "unknown unknown@example.com")
    return {"User-Agent": user_agent}


def get_cik_for_ticker(ticker: str) -> str:
    """
    SEC identifies companies by CIK number, not ticker. This maps
    ticker -> CIK using SEC's own ticker lookup file.
    """
    url = f"{SEC_BASE}/files/company_tickers.json"
    resp = requests.get(url, headers=_headers())
    resp.raise_for_status()
    data = resp.json()

    ticker = ticker.upper()
    for entry in data.values():
        if entry["ticker"] == ticker:
            # CIKs need to be zero-padded to 10 digits for most EDGAR endpoints
            return str(entry["cik_str"]).zfill(10)

    raise ValueError(f"Could not find CIK for ticker '{ticker}'")


def get_latest_10k_url(cik: str) -> str:
    """
    Given a CIK, find the most recently filed 10-K and return the URL
    of the primary filing document.
    """
    url = f"{SEC_DATA}/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=_headers())
    resp.raise_for_status()
    data = resp.json()

    recent = data["filings"]["recent"]
    forms = recent["form"]
    accession_numbers = recent["accessionNumber"]
    primary_documents = recent["primaryDocument"]

    for i, form in enumerate(forms):
        if form == "10-K":
            accession_no_dashes = accession_numbers[i].replace("-", "")
            doc = primary_documents[i]
            cik_no_padding = str(int(cik))
            return f"{SEC_BASE}/Archives/edgar/data/{cik_no_padding}/{accession_no_dashes}/{doc}"

    raise ValueError(f"No 10-K found for CIK {cik}")


def fetch_filing_text(filing_url: str) -> str:
    """Downloads the raw HTML/text of a filing document."""
    resp = requests.get(filing_url, headers=_headers())
    resp.raise_for_status()
    return resp.text


def get_latest_10k_text(ticker: str) -> dict:
    """
    Convenience function: ticker in, raw filing HTML + metadata out.
    """
    cik = get_cik_for_ticker(ticker)
    filing_url = get_latest_10k_url(cik)
    raw_html = fetch_filing_text(filing_url)
    return {
        "ticker": ticker.upper(),
        "cik": cik,
        "filing_url": filing_url,
        "raw_html": raw_html,
    }


if __name__ == "__main__":
    # Quick manual test: python src/edgar_fetch.py
    from dotenv import load_dotenv
    load_dotenv()

    result = get_latest_10k_text("AAPL")
    print(f"Ticker: {result['ticker']}")
    print(f"Filing URL: {result['filing_url']}")
    print(f"Raw HTML length: {len(result['raw_html'])} characters")
