"""
Pulls historical price data and computes pairwise correlation.
This is the "traditional" signal that the theme comparison is meant
to complement -- shared risk theme + LOW price correlation is the
interesting flag this whole project is built to surface.
"""

import yfinance as yf
import pandas as pd

# yfinance keeps a small internal cache database. If this project runs from
# a Google Drive-mounted path (e.g. Colab's /content/drive/MyDrive/...),
# that cache can throw "database is locked" errors because Drive's mount
# doesn't handle SQLite file locking the same way local disk does.
# Point the cache at local disk instead to avoid this.
try:
    yf.set_tz_cache_location("/tmp/yfinance_cache")
except Exception:
    pass  # older yfinance versions may not have this function


def get_price_correlation(tickers: list[str], period: str = "1y") -> pd.DataFrame:
    """
    Returns a correlation matrix (DataFrame) of daily returns for the
    given tickers over the given period (default: 1 year).
    """
    data = yf.download(tickers, period=period, progress=False, auto_adjust=True)["Close"]

    # yfinance returns a Series instead of DataFrame if only one ticker given
    if isinstance(data, pd.Series):
        raise ValueError("Need at least 2 tickers to compute correlation")

    if data.isna().all().all():
        raise RuntimeError(
            "yfinance returned no price data at all (all NaN). This usually "
            "means the download failed silently -- check your internet "
            "connection, or if running from Google Drive in Colab, try "
            "restarting the runtime (Runtime > Restart session)."
        )

    daily_returns = data.pct_change(fill_method=None).dropna()
    return daily_returns.corr()


def get_pair_correlation(corr_matrix: pd.DataFrame, ticker_a: str, ticker_b: str) -> float:
    """Convenience accessor for a single pair's correlation value."""
    return round(float(corr_matrix.loc[ticker_a, ticker_b]), 3)


if __name__ == "__main__":
    # Quick manual test: python src/price_correlation.py
    corr = get_price_correlation(["AAPL", "MSFT", "NVDA"])
    print(corr)
