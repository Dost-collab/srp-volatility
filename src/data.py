"""
src/data.py
Task 2.1 — fetch and cache raw price data for the 6 series.
Task 2.2 — merge into one aligned, cleaned price panel.
"""

import pandas as pd
import yfinance as yf
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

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


def load_close(ticker: str) -> pd.Series:
    """Load a cached raw price series and return just its Close column."""
    df = pd.read_parquet(RAW_DIR / f"{ticker}.parquet")
    if isinstance(df.columns, pd.MultiIndex):
        close = df["Close"].iloc[:, 0]
    else:
        close = df["Close"]
    close.name = ticker
    return close


def build_price_panel(tickers: list, calendar_ticker: str = "^GSPC") -> pd.DataFrame:
    """
    Merge Close prices for all tickers onto calendar_ticker's trading days.
    Forward-fills gaps of up to 3 days, then drops any row where a series
    is still missing after that (this naturally truncates the start of the
    sample to when the latest-starting series, e.g. GC=F, has data).
    """
    calendar = load_close(calendar_ticker).index
    data = {t: load_close(t) for t in tickers}
    panel = pd.DataFrame(data).reindex(calendar)
    panel = panel.ffill(limit=3)
    panel = panel.dropna()
    return panel


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Save a processed DataFrame to data/processed/{name}.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path)
    return path


if __name__ == "__main__":
    # Task 2.1 — fetch and cache raw series (safe to re-run; overwrites)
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

    # Task 2.2 — merge into one aligned, cleaned panel
    print("\nBuilding merged price panel ...")
    panel = build_price_panel(TICKERS)
    print(f"  panel shape: {panel.shape}")
    print(f"  panel date range: {panel.index.min().date()} to {panel.index.max().date()}")
    print(f"  remaining NaNs: {panel.isna().sum().sum()}")

    path = save_processed(panel, "prices")
    print(f"  saved -> {path}")

    print("\nCrisis-date spot check (1-day % change, all 6 series):")
    returns_check = panel.pct_change()
    for date in ["2008-09-15", "2020-03-16", "2022-06-13"]:
        row = returns_check.asof(date)
        print(f"\n  {date}:")
        print((row * 100).round(2).to_string())