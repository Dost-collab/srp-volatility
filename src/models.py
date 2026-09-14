"""
src/models.py
Task 3.2 — HAR-RV baseline.
Task 3.3 — HAR-X (adds 15 intermarket predictor columns).
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from evaluate import walk_forward_splits, build_modeling_dataset, qlike_loss, mse_loss

HAR_RV_COLS = ["^GSPC_d", "^GSPC_w", "^GSPC_m"]
TABLES_DIR = Path("reports/tables")


def fit_har_ols(y_train: pd.Series, X_train: pd.DataFrame, cols: list):
    """Fit an OLS HAR-style model using the given predictor columns."""
    X = sm.add_constant(X_train[cols], has_constant="add")
    model = sm.OLS(y_train, X)
    return model.fit()


def predict_har_ols(results, X_test: pd.DataFrame, cols: list) -> pd.Series:
    """
    Predict next-day VARIANCE (level, not log), with the lognormal mean
    correction: E[RV] = exp(y_hat_log + sigma^2/2).
    """
    X = sm.add_constant(X_test[cols], has_constant="add")
    y_hat_log = results.predict(X)
    sigma2 = results.mse_resid
    return np.exp(y_hat_log + sigma2 / 2)


def fit_har_rv(y_train, X_train_har):
    """HAR-RV: OLS using only SPX's own 3 lag columns."""
    return fit_har_ols(y_train, X_train_har, HAR_RV_COLS)


def predict_har_rv(results, X_test):
    return predict_har_ols(results, X_test, HAR_RV_COLS)


def fit_har_x(y_train, X_train, cols):
    """HAR-X: OLS using all 18 columns (SPX + 5 intermarket assets)."""
    return fit_har_ols(y_train, X_train, cols)


def predict_har_x(results, X_test, cols):
    return predict_har_ols(results, X_test, cols)


def run_walk_forward(X, y_log, y_level, splits, cols):
    """Run the walk-forward loop for an OLS HAR-style model using `cols`."""
    all_preds = []
    last_results = None
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx]

        last_results = fit_har_ols(y_train, X_train, cols)
        rv_hat = predict_har_ols(last_results, X_test, cols)

        block = pd.DataFrame({
            "rv_actual": y_level.iloc[test_idx].values,
            "rv_forecast": rv_hat.values,
        }, index=X.index[test_idx])
        all_preds.append(block)

    oos = pd.concat(all_preds).sort_index()
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos, last_results


def report(name, oos):
    print(f"\n{name}:")
    print(f"  OOS QLIKE: mean={oos['qlike'].mean():.4f}  median={oos['qlike'].median():.4f}")
    print(f"  OOS MSE:   mean={oos['mse'].mean():.8f}  median={oos['mse'].median():.8f}")


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    print(f"Modeling dataset: {X.shape[0]} rows")

    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))
    print(f"Walk-forward splits: {len(splits)}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # Task 3.2 — HAR-RV
    oos_har_rv, results_har_rv = run_walk_forward(X, y_log, y_level, splits, HAR_RV_COLS)
    report("HAR-RV", oos_har_rv)
    oos_har_rv.to_parquet(TABLES_DIR / "har_rv_predictions.parquet")

    # Task 3.3 — HAR-X (all 18 columns)
    HAR_X_COLS = list(features.columns)
    oos_har_x, results_har_x = run_walk_forward(X, y_log, y_level, splits, HAR_X_COLS)
    report("HAR-X", oos_har_x)
    oos_har_x.to_parquet(TABLES_DIR / "har_x_predictions.parquet")

    print("\n=== HAR-RV vs HAR-X ===")
    comparison = pd.DataFrame({
        "HAR-RV": [oos_har_rv["qlike"].mean(), oos_har_rv["qlike"].median(),
                   oos_har_rv["mse"].mean(), oos_har_rv["mse"].median()],
        "HAR-X": [oos_har_x["qlike"].mean(), oos_har_x["qlike"].median(),
                  oos_har_x["mse"].mean(), oos_har_x["mse"].median()],
    }, index=["QLIKE mean", "QLIKE median", "MSE mean", "MSE median"])
    print(comparison.to_string())

    qlike_improvement = (1 - oos_har_x["qlike"].median() / oos_har_rv["qlike"].median()) * 100
    print(f"\nHAR-X QLIKE median improvement over HAR-RV (median, the robust number): {qlike_improvement:.1f}%")