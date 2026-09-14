"""
src/evaluate.py
Task 3.1 — walk-forward (expanding window) cross-validation framework.
Task 3.2 (shared helpers) — dataset alignment, QLIKE/MSE loss functions.
"""

import numpy as np
import pandas as pd


def walk_forward_splits(dates: pd.DatetimeIndex, min_train_end: str, test_freq: int):
    """
    Yields (train_idx, test_idx) — integer position arrays into `dates` —
    for expanding-window walk-forward validation.

    Training always starts at dates[0]. The first training window ends at
    the last date <= min_train_end. After each test block, the training
    window expands to absorb it (expanding window, not rolling).
    """
    min_train_end_ts = pd.Timestamp(min_train_end)
    train_end_pos = dates.searchsorted(min_train_end_ts, side="right") - 1
    if train_end_pos < 0:
        raise ValueError("min_train_end is before the first date in `dates`.")

    n = len(dates)
    while train_end_pos < n - 1:
        test_start = train_end_pos + 1
        test_end = min(test_start + test_freq, n)
        train_idx = np.arange(0, train_end_pos + 1)
        test_idx = np.arange(test_start, test_end)
        yield train_idx, test_idx
        train_end_pos = test_end - 1


def build_modeling_dataset(features: pd.DataFrame, rv_target: pd.DataFrame):
    """
    Align features (known at close of day t) with next-day targets: both
    log_RV (for training) and RV level (for QLIKE/MSE evaluation). This is
    the actual look-ahead guard — features at t must never pair with t's
    own outcome, only t+1's.

    Returns (X, y_log, y_level), all sharing the same index. The last
    feature row is dropped (no t+1 exists for it).
    """
    common_dates = features.index.intersection(rv_target.index)
    features = features.loc[common_dates].sort_index()
    rv_target = rv_target.loc[common_dates].sort_index()

    y_log = rv_target["log_RV"].shift(-1)
    y_level = rv_target["RV"].shift(-1)

    X = features.iloc[:-1]
    y_log = y_log.iloc[:-1]
    y_level = y_level.iloc[:-1]

    assert X.index.equals(y_log.index) and X.index.equals(y_level.index)
    assert not y_log.isna().any() and not y_level.isna().any(), \
        "Target has NaNs after alignment — check shift logic."

    return X, y_log, y_level


def qlike_loss(rv_actual, rv_forecast, epsilon=1e-8):
    """
    QLIKE loss (Patton 2011, zero-minimum form): RV/h - ln(RV/h) - 1.
    Floors rv_actual at epsilon (same floor used for the log-RV target in
    Task 2.4) — without it, a day where realized RV is ~0 sends the loss
    to +infinity regardless of forecast quality, which is a property of
    the formula itself, not a forecasting error.
    """
    rv_actual_floored = np.maximum(rv_actual, epsilon)
    ratio = rv_actual_floored / rv_forecast
    return ratio - np.log(ratio) - 1


def mse_loss(rv_actual, rv_forecast):
    """Squared error loss, computed on RV level (not log) for comparability with prior literature."""
    return (rv_actual - rv_forecast) ** 2


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    dates = features.index
    print(f"Loaded feature matrix: {len(dates)} dates, {dates.min().date()} to {dates.max().date()}")

    splits = list(walk_forward_splits(dates, min_train_end="2017-12-31", test_freq=22))
    print(f"Number of walk-forward splits: {len(splits)}")

    first_train_idx, first_test_idx = splits[0]
    first_train_end_date = dates[first_train_idx[-1]]
    assert first_train_end_date <= pd.Timestamp("2017-12-31"), \
        f"First train window ends {first_train_end_date}, after the cutoff!"
    print(f"First train window: {dates[first_train_idx[0]].date()} to {first_train_end_date.date()} "
          f"({len(first_train_idx)} days)")
    print(f"First test window: {dates[first_test_idx[0]].date()} to {dates[first_test_idx[-1]].date()} "
          f"({len(first_test_idx)} days)")

    for train_idx, test_idx in splits:
        overlap = set(dates[train_idx]) & set(dates[test_idx])
        assert not overlap, f"Overlap found between train and test dates: {overlap}"

    train_sizes = [len(train_idx) for train_idx, _ in splits]
    assert all(a <= b for a, b in zip(train_sizes, train_sizes[1:])), \
        "Train window size did not monotonically grow — not an expanding window!"

    all_test_dates = np.concatenate([dates[test_idx] for _, test_idx in splits])
    assert len(all_test_dates) == len(set(all_test_dates)), "A date appeared in more than one test block!"
    expected_count = len(dates) - len(first_train_idx)
    assert len(all_test_dates) == expected_count, \
        f"Test dates cover {len(all_test_dates)} days, expected {expected_count}"

    print("\nAll checks passed: expanding window, no train/test overlap, "
          "no skipped or duplicated test dates.")