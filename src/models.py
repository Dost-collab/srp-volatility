"""
src/models.py
Task 3.2 — HAR-RV baseline.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path

from evaluate import walk_forward_splits, build_modeling_dataset, qlike_loss, mse_loss

HAR_RV_COLS = ["^GSPC_d", "^GSPC_w", "^GSPC_m"]
TABLES_DIR = Path("reports/tables")


def fit_har_rv(y_train: pd.Series, X_train_har: pd.DataFrame):
    """Fit HAR-RV via OLS: next-day log-RV ~ intercept + daily/weekly/monthly SPX RV lags."""
    X = sm.add_constant(X_train_har[HAR_RV_COLS], has_constant="add")
    model = sm.OLS(y_train, X)
    return model.fit()


def predict_har_rv(results, X_test: pd.DataFrame) -> pd.Series:
    """
    Predict next-day VARIANCE (level, not log), with the lognormal mean
    correction: E[RV] = exp(y_hat_log + sigma^2/2). Without this, exp() of
    the raw log prediction gives the conditional MEDIAN, not the mean QLIKE
    is minimized at.
    """
    X = sm.add_constant(X_test[HAR_RV_COLS], has_constant="add")
    y_hat_log = results.predict(X)
    sigma2 = results.mse_resid
    return np.exp(y_hat_log + sigma2 / 2)


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    print(f"Modeling dataset: {X.shape[0]} rows")

    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))
    print(f"Walk-forward splits: {len(splits)}")

    all_preds = []
    results = None
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx]

        results = fit_har_rv(y_train, X_train)
        rv_hat = predict_har_rv(results, X_test)

        block = pd.DataFrame({
            "rv_actual": y_level.iloc[test_idx].values,
            "rv_forecast": rv_hat.values,
        }, index=X.index[test_idx])
        all_preds.append(block)

    oos = pd.concat(all_preds).sort_index()
    print(f"OOS predictions: {oos.shape[0]} rows, {oos.index.min().date()} to {oos.index.max().date()}")

    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)

    print(f"\nOOS QLIKE: mean={oos['qlike'].mean():.4f}  median={oos['qlike'].median():.4f}")
    print(f"OOS MSE:   mean={oos['mse'].mean():.8f}  median={oos['mse'].median():.8f}")

    print("\nFinal split HAR-RV coefficients (most training data used):")
    print(results.params.to_string())

    print("\nDiagnostics — is a handful of extreme forecasts driving the average?")
    print(f"  QLIKE: mean={oos['qlike'].mean():.4f}  median={oos['qlike'].median():.4f}  max={oos['qlike'].max():.4f}")
    print(f"  MSE:   mean={oos['mse'].mean():.8f}  median={oos['mse'].median():.8f}  max={oos['mse'].max():.4f}")
    print(f"  rv_forecast: min={oos['rv_forecast'].min():.6f}  median={oos['rv_forecast'].median():.6f}  max={oos['rv_forecast'].max():.6f}")
    print(f"  rv_actual:   min={oos['rv_actual'].min():.6f}  median={oos['rv_actual'].median():.6f}  max={oos['rv_actual'].max():.6f}")

    print("\nWorst 5 days by QLIKE:")
    print(oos.sort_values("qlike", ascending=False).head(5).to_string())

    print("\nCorrelation among the 3 HAR-RV predictors (full sample):")
    print(X[HAR_RV_COLS].corr().to_string())

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TABLES_DIR / "har_rv_predictions.parquet"
    oos.to_parquet(out_path)
    print(f"saved -> {out_path}")