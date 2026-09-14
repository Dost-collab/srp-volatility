"""
src/data.py
Task 2.1 — fetch and cache raw price data for the 6 series.
Task 2.2 — merge into one aligned, cleaned price panel.
Task 2.3 — compute daily returns (log returns, except ^TNX = level change).
"""

import numpy as np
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
    is still missing after that.
    """
    calendar = load_close(calendar_ticker).index
    data = {t: load_close(t) for t in tickers}
    panel = pd.DataFrame(data).reindex(calendar)
    panel = panel.ffill(limit=3)
    panel = panel.dropna()
    return panel


def compute_returns(panel: pd.DataFrame, level_change_cols: list = None) -> pd.DataFrame:
    """
    Daily log returns for every column, except columns in level_change_cols
    which get a plain difference instead (used for ^TNX, a yield not a
    price). Reports any date where a price was non-positive (log undefined)
    before dropping it, instead of dropping it silently.
    """
    if level_change_cols is None:
        level_change_cols = []
    returns = pd.DataFrame(index=panel.index)
    for col in panel.columns:
        if col in level_change_cols:
            returns[col] = panel[col].diff()
        else:
            returns[col] = np.log(panel[col] / panel[col].shift(1))

    bad_mask = ~np.isfinite(returns).all(axis=1)
    bad_dates = [d for d in returns.index[bad_mask] if d != panel.index[0]]
    if bad_dates:
        print(f"  Non-finite return(s) on {len(bad_dates)} date(s) beyond the expected leading NaN:")
        for d in bad_dates:
            print(f"    {d.date()}: prices that day = {panel.loc[d].to_dict()}")

    returns = returns.dropna()
    return returns


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Save a processed DataFrame to data/processed/{name}.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path)
    return path


if __name__ == "__main__":
    # Task 2.1 — fetch and cache raw series
    for ticker in TICKERS:
        print(f"Fetching {ticker} ...")
        try:
            df = fetch_yfinance(ticker, START, END)
        except ValueError as e:
            print(f"  FAILED: {e}")
            continue
        path = save_raw(df, ticker)
        print(f"  saved {len(df)} rows -> {path}")

    # Task 2.2 — merge into one aligned, cleaned panel
    print("\nBuilding merged price panel ...")
    panel = build_price_panel(TICKERS)
    print(f"  panel shape: {panel.shape}")
    save_processed(panel, "prices")

    # Task 2.3 — daily returns
    print("\nComputing daily returns ...")
    returns = compute_returns(panel, level_change_cols=["^TNX"])
    print(f"  returns shape: {returns.shape}")
    print(f"  first date: {returns.index.min().date()}")
    print(f"  last date: {returns.index.max().date()}")
    path = save_processed(returns, "returns")
    print(f"  saved -> {path}")
    print("\n  returns summary:")
    print(returns.describe().to_string())