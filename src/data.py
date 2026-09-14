"""
src/data.py
Task 2.1 — fetch and cache raw price data for the 6 series.
Task 2.2 — merge into one aligned, cleaned price panel.
Task 2.3 — compute daily returns (log returns, except ^TNX = level change).
Task 2.4 — SPX realized volatility target (RV, log-RV).
Task 2.5 — HAR-X feature matrix (18 columns: daily/weekly/monthly RV lags x 6 assets).
Task 2.6 — sanity checks before modelling starts.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")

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


def compute_rv_target(returns: pd.DataFrame, price_col: str = "^GSPC", epsilon: float = 1e-8) -> pd.DataFrame:
    """
    SPX realized volatility target: RV_t = r_t^2 (squared daily log return).
    log_RV = log(RV_t + epsilon) — epsilon floors RV before the log so a
    near-zero return day doesn't produce log(0) = -inf.
    """
    rv = returns[price_col] ** 2
    log_rv = np.log(rv + epsilon)
    out = pd.DataFrame({"RV": rv, "log_RV": log_rv})
    return out


def plot_log_rv(rv_df: pd.DataFrame, path: Path):
    """Quick time-series plot of log-RV, saved to file (no popup window)."""
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(rv_df.index, rv_df["log_RV"], linewidth=0.5)
    ax.set_title("S&P 500 log-RV (squared daily log return), 2000-2026")
    ax.set_xlabel("Date")
    ax.set_ylabel("log(RV + epsilon)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compute_asset_rv(returns: pd.DataFrame) -> pd.DataFrame:
    """Squared daily return for every asset — each asset's own 'RV'."""
    return returns ** 2


def build_har_features(asset_rv: pd.DataFrame) -> pd.DataFrame:
    """
    3 HAR lag features per asset:
      {asset}_d : daily   = RV_t
      {asset}_w : weekly  = mean of RV over the last 5 trading days (incl. t)
      {asset}_m : monthly = mean of RV over the last 22 trading days (incl. t)
    6 assets x 3 lags = 18 columns. Drops the leading rows that don't yet
    have a full 22-day window.
    """
    features = {}
    for col in asset_rv.columns:
        features[f"{col}_d"] = asset_rv[col]
        features[f"{col}_w"] = asset_rv[col].rolling(5).mean()
        features[f"{col}_m"] = asset_rv[col].rolling(22).mean()
    feat_df = pd.DataFrame(features, index=asset_rv.index)
    feat_df = feat_df.dropna()
    return feat_df


def save_processed(df: pd.DataFrame, name: str) -> Path:
    """Save a processed DataFrame to data/processed/{name}.parquet."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(path)
    return path


def plot_rv_with_crises(rv_df: pd.DataFrame, path: Path):
    """Log-RV time series with the 2008 / 2020 / 2022 crisis periods shaded."""
    crisis_periods = [
        ("2008-01-01", "2009-06-30", "GFC"),
        ("2020-02-01", "2020-06-30", "COVID"),
        ("2022-01-01", "2022-12-31", "2022 inflation shock"),
    ]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(rv_df.index, rv_df["log_RV"], linewidth=0.5, color="steelblue")
    for start, end, label in crisis_periods:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="red", alpha=0.15)
    ax.set_title("S&P 500 log-RV with crisis periods shaded")
    ax.set_xlabel("Date")
    ax.set_ylabel("log(RV + epsilon)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rv_correlation(asset_rv: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Correlation heatmap of the 6 assets' own RV series. Returns the matrix."""
    corr = asset_rv.corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="correlation")
    ax.set_title("Correlation of daily RV across the 6 assets")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return corr


def plot_rv_distribution(rv_df: pd.DataFrame, path: Path):
    """Histogram of RV (level) — expected to be right-skewed."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(rv_df["RV"], bins=100, color="steelblue")
    ax.set_title("Distribution of RV (level) — expect right-skew")
    ax.set_xlabel("RV")
    ax.set_ylabel("count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_log_rv_distribution(rv_df: pd.DataFrame, path: Path):
    """Histogram of log-RV — expected to be more symmetric than RV."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(rv_df["log_RV"], bins=100, color="steelblue")
    ax.set_title("Distribution of log-RV — expect more symmetric")
    ax.set_xlabel("log(RV + epsilon)")
    ax.set_ylabel("count")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
    save_processed(returns, "returns")

    # Task 2.4 — SPX RV target
    print("\nComputing SPX RV target ...")
    rv_target = compute_rv_target(returns, price_col="^GSPC", epsilon=1e-8)
    print(f"  rv_target shape: {rv_target.shape}")
    save_processed(rv_target, "rv_target")
    plot_log_rv(rv_target, FIGURES_DIR / "rv_target_check.png")

    # Task 2.5 — HAR-X feature matrix
    print("\nBuilding HAR-X feature matrix ...")
    asset_rv = compute_asset_rv(returns)
    features = build_har_features(asset_rv)
    print(f"  feature matrix shape: {features.shape}")
    save_processed(features, "features_har_x")

    # Task 2.6 — sanity checks
    print("\nRunning Task 2.6 sanity checks ...")
    checks_dir = FIGURES_DIR / "data_checks"

    plot_rv_with_crises(rv_target, checks_dir / "rv_time_series_crises.png")
    print(f"  saved -> {checks_dir / 'rv_time_series_crises.png'}")

    corr = plot_rv_correlation(asset_rv, checks_dir / "rv_correlation_matrix.png")
    print(f"  saved -> {checks_dir / 'rv_correlation_matrix.png'}")
    print("  correlation matrix (asset RV, pairwise):")
    print(corr.round(2).to_string())

    plot_rv_distribution(rv_target, checks_dir / "rv_distribution.png")
    print(f"  saved -> {checks_dir / 'rv_distribution.png'}")

    plot_log_rv_distribution(rv_target, checks_dir / "log_rv_distribution.png")
    print(f"  saved -> {checks_dir / 'log_rv_distribution.png'}")

    n_nan_features = features.isna().sum().sum()
    print(f"  remaining NaNs in feature matrix: {n_nan_features}")