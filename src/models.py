"""
src/models.py
Task 3.2 — HAR-RV baseline.
Task 3.3 — HAR-X (adds 15 intermarket predictor columns).
Task 3.4 — LASSO.
Task 3.5 — results table (HAR-RV vs HAR-X vs LASSO).
Task 3.6 — OOS R^2 sanity check against a derived noise ceiling.
Task 4.1 — Random Forest.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor

from evaluate import walk_forward_splits, build_modeling_dataset, qlike_loss, mse_loss

HAR_RV_COLS = ["^GSPC_d", "^GSPC_w", "^GSPC_m"]
TABLES_DIR = Path("reports/tables")


def fit_har_ols(y_train: pd.Series, X_train: pd.DataFrame, cols: list):
    X = sm.add_constant(X_train[cols], has_constant="add")
    model = sm.OLS(y_train, X)
    return model.fit()


def predict_har_ols(results, X_test: pd.DataFrame, cols: list) -> pd.Series:
    X = sm.add_constant(X_test[cols], has_constant="add")
    y_hat_log = results.predict(X)
    sigma2 = results.mse_resid
    return np.exp(y_hat_log + sigma2 / 2)


def fit_har_rv(y_train, X_train_har):
    return fit_har_ols(y_train, X_train_har, HAR_RV_COLS)


def predict_har_rv(results, X_test):
    return predict_har_ols(results, X_test, HAR_RV_COLS)


def run_walk_forward(X, y_log, y_level, splits, cols):
    all_preds = []
    last_results = None
    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx]
        last_results = fit_har_ols(y_train, X_train, cols)

        X_test_const = sm.add_constant(X_test[cols], has_constant="add")
        y_hat_log_raw = last_results.predict(X_test_const)
        sigma2 = last_results.mse_resid
        rv_hat = np.exp(y_hat_log_raw + sigma2 / 2)

        block = pd.DataFrame({
            "rv_actual": y_level.iloc[test_idx].values,
            "rv_forecast": rv_hat.values,
            "log_rv_pred_raw": y_hat_log_raw.values,
        }, index=X.index[test_idx])
        all_preds.append(block)

    oos = pd.concat(all_preds).sort_index()
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos, last_results


def run_walk_forward_lasso(X, y_log, y_level, splits, cols):
    all_preds = []
    selection_counts = Counter()
    last_alpha = None
    n_splits_done = 0

    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx][cols], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx][cols]

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        tscv = TimeSeriesSplit(n_splits=5)
        lasso = LassoCV(cv=tscv, max_iter=10000, random_state=0)
        lasso.fit(X_train_scaled, y_train.values)
        last_alpha = lasso.alpha_

        y_hat_train_log = lasso.predict(X_train_scaled)
        resid = y_train.values - y_hat_train_log
        k = int(np.sum(lasso.coef_ != 0)) + 1
        dof = max(len(resid) - k, 1)
        sigma2 = np.sum(resid ** 2) / dof

        y_hat_test_log = lasso.predict(X_test_scaled)
        rv_forecast = np.exp(y_hat_test_log + sigma2 / 2)

        block = pd.DataFrame({
            "rv_actual": y_level.iloc[test_idx].values,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
        }, index=X.index[test_idx])
        all_preds.append(block)

        for c, coef in zip(cols, lasso.coef_):
            if coef != 0:
                selection_counts[c] += 1
        n_splits_done += 1

    oos = pd.concat(all_preds).sort_index()
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)

    selection_freq = pd.Series(selection_counts).reindex(cols, fill_value=0) / n_splits_done
    return oos, selection_freq, last_alpha


def run_walk_forward_rf(X, y_log, y_level, splits, cols, n_estimators=500, min_samples_leaf=5, random_state=0):
    """
    Walk-forward Random Forest. No feature scaling needed. Same lognormal
    mean correction as the other models, using RF's own in-sample residual
    variance — a consistency choice for fair comparison across the ladder,
    not a rigorous distributional assumption for trees (note this in Ch.3).
    """
    all_preds = []
    last_importances = None

    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx][cols], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx][cols]

        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=None,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
        )
        rf.fit(X_train, y_train.values)

        y_hat_train_log = rf.predict(X_train)
        resid = y_train.values - y_hat_train_log
        sigma2 = np.var(resid)

        y_hat_test_log = rf.predict(X_test)
        rv_forecast = np.exp(y_hat_test_log + sigma2 / 2)

        block = pd.DataFrame({
            "rv_actual": y_level.iloc[test_idx].values,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
        }, index=X.index[test_idx])
        all_preds.append(block)
        last_importances = rf.feature_importances_

    oos = pd.concat(all_preds).sort_index()
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)

    importances = pd.Series(last_importances, index=cols).sort_values(ascending=False)
    return oos, importances


def report(name, oos):
    print(f"\n{name}:")
    print(f"  OOS QLIKE: mean={oos['qlike'].mean():.4f}  median={oos['qlike'].median():.4f}")
    print(f"  OOS MSE:   mean={oos['mse'].mean():.8f}  median={oos['mse'].median():.8f}")


def r_squared(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot


def df_to_markdown_table(df):
    lines = ["| metric | " + " | ".join(df.columns) + " |",
             "|---" * (len(df.columns) + 1) + "|"]
    for idx, row in df.iterrows():
        vals = " | ".join(f"{v:.6g}" for v in row)
        lines.append(f"| {idx} | {vals} |")
    return "\n".join(lines)


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    print(f"Modeling dataset: {X.shape[0]} rows")

    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))
    print(f"Walk-forward splits: {len(splits)}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    HAR_X_COLS = list(features.columns)

    # Task 3.2 — HAR-RV
    oos_har_rv, _ = run_walk_forward(X, y_log, y_level, splits, HAR_RV_COLS)
    report("HAR-RV", oos_har_rv)
    oos_har_rv.to_parquet(TABLES_DIR / "har_rv_predictions.parquet")

    # Task 3.3 — HAR-X
    oos_har_x, _ = run_walk_forward(X, y_log, y_level, splits, HAR_X_COLS)
    report("HAR-X", oos_har_x)
    oos_har_x.to_parquet(TABLES_DIR / "har_x_predictions.parquet")

    # Task 3.4 — LASSO
    print("\nRunning LASSO (slower — ~100 splits, each with its own internal CV search) ...")
    oos_lasso, selection_freq, last_alpha = run_walk_forward_lasso(X, y_log, y_level, splits, HAR_X_COLS)
    report("LASSO", oos_lasso)
    oos_lasso.to_parquet(TABLES_DIR / "lasso_predictions.parquet")
    print(f"\nLASSO alpha (final split): {last_alpha:.6f}")
    print("\nFeature selection frequency across all 100 splits (non-zero coefficient):")
    print(selection_freq.sort_values(ascending=False).to_string())

    # Task 3.5 — results table
    print("\n=== Week 3 Results: HAR-RV vs HAR-X vs LASSO ===")
    comparison = pd.DataFrame({
        "HAR-RV": [oos_har_rv["qlike"].mean(), oos_har_rv["qlike"].median(),
                   oos_har_rv["mse"].mean(), oos_har_rv["mse"].median()],
        "HAR-X": [oos_har_x["qlike"].mean(), oos_har_x["qlike"].median(),
                  oos_har_x["mse"].mean(), oos_har_x["mse"].median()],
        "LASSO": [oos_lasso["qlike"].mean(), oos_lasso["qlike"].median(),
                  oos_lasso["mse"].mean(), oos_lasso["mse"].median()],
    }, index=["QLIKE mean", "QLIKE median", "MSE mean", "MSE median"])
    print(comparison.to_string())

    comparison.to_csv(TABLES_DIR / "week3_results.csv")
    with open(TABLES_DIR / "week3_results.md", "w") as f:
        f.write("# Week 3 Results — HAR-RV vs HAR-X vs LASSO\n\n")
        f.write(df_to_markdown_table(comparison))
        f.write("\n")
    print(f"\nSaved -> {TABLES_DIR / 'week3_results.csv'} and .md")

    # Task 3.6 — OOS R^2 sanity check
    print("\n=== Task 3.6: OOS R\u00b2 sanity check ===")
    for name, oos in [("HAR-RV", oos_har_rv), ("HAR-X", oos_har_x), ("LASSO", oos_lasso)]:
        actual_log = np.log(oos["rv_actual"].values + 1e-8)
        r2_log_raw = r_squared(actual_log, oos["log_rv_pred_raw"].values)
        r2_level = r_squared(oos["rv_actual"].values, oos["rv_forecast"].values)
        print(f"  {name}: R\u00b2 (raw log-RV fit) = {r2_log_raw:.4f}   R\u00b2 (level RV, QLIKE-corrected) = {r2_level:.4f}")

    var_log_chisq1 = (np.pi ** 2) / 2
    var_log_rv_actual = np.var(np.log(rv_target["RV"].values + 1e-8))
    max_possible_r2 = 1 - var_log_chisq1 / var_log_rv_actual
    print(f"\nNoise ceiling check: Var(log RV), full sample = {var_log_rv_actual:.4f}")
    print(f"Theoretical max R\u00b2 given the squared-return proxy's own noise: {max_possible_r2:.4f}")

    # Task 4.1 — Random Forest
    print("\nRunning Random Forest (slower — 500 trees x 100 splits, expect a few minutes) ...")
    oos_rf, importances = run_walk_forward_rf(X, y_log, y_level, splits, HAR_X_COLS)
    report("Random Forest", oos_rf)
    oos_rf.to_parquet(TABLES_DIR / "rf_predictions.parquet")
    r2_rf = r_squared(np.log(oos_rf["rv_actual"].values + 1e-8), oos_rf["log_rv_pred_raw"].values)
    print(f"  R\u00b2 (raw log-RV fit) = {r2_rf:.4f}  (ceiling: {max_possible_r2:.4f})")
    print("\nRF feature importances (final split, top 10):")
    print(importances.head(10).to_string())