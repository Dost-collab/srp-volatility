"""
src/data.py
Task 2.1 — fetch and cache raw price data for the 6 series.
"""

import pandas as pd
import yfinance as yf
from pathlib import Path

RAW_DIR = Path("data/raw")

TICKERS = ["^GSPC", "GC=F", "CL=F", "DX-Y.NYB", "^TNX", "^VIX"]
START = "2000-01-01"
END = pd.Timestamp.today().strftime("%Y-%m-%d")


def fetch_yfinance(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download daily price data for one ticker from Yahoo Finance."""
    df = yf.download(ticker, start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for ticker: {ticker}")
    df = df.sort_index()
    assert df.index.is_unique, f"Duplicate dates in {ticker}"
    return df


def save_raw(df: pd.DataFrame, ticker: str) -> Path:
    """Save a raw price DataFrame to data/raw/{ticker}.parquet."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{ticker}.parquet"
    df.to_parquet(path)
    return path


if __name__ == "__main__":
    for ticker in TICKERS:
        print(f"Fetching {ticker} ...")
        try:
            df = fetch_yfinance(ticker, START, END)
        except ValueError as e:
            print(f"  FAILED: {e}")
            continue
        path = save_raw(df, ticker)
        print(f"  saved {len(df)} rows -> {path}")
        print(f"  date range: {df.index.min().date()} to {df.index.max().date()}")