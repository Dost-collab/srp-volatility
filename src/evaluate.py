"""
src/evaluate.py
Task 3.1 — walk-forward (expanding window) cross-validation framework.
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

    Parameters
    ----------
    dates : pd.DatetimeIndex, sorted ascending
    min_train_end : str, e.g. "2017-12-31" — last date in the first
        training window
    test_freq : int — number of trading days in each test block

    Yields
    ------
    (train_idx, test_idx) : tuple of np.ndarray of integer positions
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


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    dates = features.index
    print(f"Loaded feature matrix: {len(dates)} dates, {dates.min().date()} to {dates.max().date()}")

    splits = list(walk_forward_splits(dates, min_train_end="2017-12-31", test_freq=22))
    print(f"Number of walk-forward splits: {len(splits)}")

    # Check 1: first training window ends on/before the cutoff.
    first_train_idx, first_test_idx = splits[0]
    first_train_end_date = dates[first_train_idx[-1]]
    assert first_train_end_date <= pd.Timestamp("2017-12-31"), \
        f"First train window ends {first_train_end_date}, after the cutoff!"
    print(f"First train window: {dates[first_train_idx[0]].date()} to {first_train_end_date.date()} "
          f"({len(first_train_idx)} days)")
    print(f"First test window: {dates[first_test_idx[0]].date()} to {dates[first_test_idx[-1]].date()} "
          f"({len(first_test_idx)} days)")

    # Check 2: no date is ever in both a train set and its own test set
    # (this is the look-ahead-bias guard).
    for train_idx, test_idx in splits:
        overlap = set(dates[train_idx]) & set(dates[test_idx])
        assert not overlap, f"Overlap found between train and test dates: {overlap}"

    # Check 3: train windows strictly expand, never shrink.
    train_sizes = [len(train_idx) for train_idx, _ in splits]
    assert all(a <= b for a, b in zip(train_sizes, train_sizes[1:])), \
        "Train window size did not monotonically grow — not an expanding window!"

    # Check 4: every date after the first train window appears in exactly
    # one test block (no date skipped, no date double-counted).
    all_test_dates = np.concatenate([dates[test_idx] for _, test_idx in splits])
    assert len(all_test_dates) == len(set(all_test_dates)), "A date appeared in more than one test block!"
    expected_count = len(dates) - len(first_train_idx)
    assert len(all_test_dates) == expected_count, \
        f"Test dates cover {len(all_test_dates)} days, expected {expected_count}"

    print("\nAll checks passed: expanding window, no train/test overlap, "
          "no skipped or duplicated test dates.")