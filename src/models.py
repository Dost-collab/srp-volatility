"""
src/models.py
Task 3.2-3.6 — HAR-RV, HAR-X, LASSO walk-forward models + comparison table.
Task 4.1 — Random Forest walk-forward.
Task 4.2 — XGBoost walk-forward, small fixed hyperparameter grid (no Optuna).
Fix 2026-09-16 - log-RV to RV conversion now uses a holdout smearing factor
(Duan 1983), the same rule for all 5 models, instead of exp(sigma^2 / 2).
Update 2026-09-16 (student decisions) - features are now logs, and VIX enters
as implied variance (see rebuild_features.py). Added XGBoost on the 3 S&P 500
columns only (ablation). XGBoost settings are saved to xgb_best_params.json.
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from pathlib import Path
from collections import Counter
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from evaluate import walk_forward_splits, build_modeling_dataset, qlike_loss, mse_loss

HAR_RV_COLS = ["^GSPC_d", "^GSPC_w", "^GSPC_m"]
TABLES_DIR = Path("reports/tables")

XGB_GRID = [
    {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300},
    {"max_depth": 3, "learning_rate": 0.10, "n_estimators": 300},
    {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300},
    {"max_depth": 4, "learning_rate": 0.10, "n_estimators": 300},
    {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 300},
    {"max_depth": 5, "learning_rate": 0.10, "n_estimators": 300},
]


def holdout_smearing(fit_predict, X_train, y_train_log, holdout=0.10, **model_args):
    """
    Duan (1983) smearing factor, measured on data the model did not train on.
    Fit on the first 90% of the training window, predict the last 10%,
    return mean(exp(actual log-RV - predicted log-RV)) on that 10%.
    RV forecast = exp(predicted log-RV) * this factor. Same rule for all 5 models.
    """
    cut = int(len(y_train_log) * (1 - holdout))
    y_hat_tail = fit_predict(X_train[:cut], y_train_log[:cut], X_train[cut:], **model_args)
    resid = y_train_log[cut:] - y_hat_tail
    factor = float(np.mean(np.exp(resid)))
    assert np.isfinite(factor) and factor > 0, f"Bad smearing factor: {factor}"
    return factor


def ols_fit_predict(X_fit, y_fit, X_pred):
    results = sm.OLS(y_fit, sm.add_constant(X_fit, has_constant="add")).fit()
    return results.predict(sm.add_constant(X_pred, has_constant="add"))


def lasso_fit_predict(X_fit, y_fit, X_pred):
    scaler = StandardScaler().fit(X_fit)
    lasso = LassoCV(cv=TimeSeriesSplit(5), max_iter=10000, random_state=0)
    lasso.fit(scaler.transform(X_fit), y_fit)
    return lasso.predict(scaler.transform(X_pred))


def rf_fit_predict(X_fit, y_fit, X_pred, n_estimators, min_samples_leaf, random_state):
    rf = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=None,
        min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1,
    )
    rf.fit(X_fit, y_fit)
    return rf.predict(X_pred)


def xgb_fit_predict(X_fit, y_fit, X_pred, params):
    model = XGBRegressor(
        **params, subsample=0.8, colsample_bytree=0.8,
        random_state=0, n_jobs=-1, verbosity=0,
    )
    model.fit(X_fit, y_fit)
    return model.predict(X_pred)


def fit_har_ols(y_train, X_train, cols):
    X_ = sm.add_constant(X_train[cols].values, has_constant="add")
    model = sm.OLS(y_train.values, X_)
    return model.fit()


def predict_har_ols(results, X_test, cols):
    X_ = sm.add_constant(X_test[cols].values, has_constant="add")
    return results.predict(X_)


def fit_har_rv(y_train, X_train):
    return fit_har_ols(y_train, X_train, HAR_RV_COLS)


def predict_har_rv(results, X_test):
    return predict_har_ols(results, X_test, HAR_RV_COLS)


def run_walk_forward(X, y_log, y_level, splits, cols):
    rows = []
    for train_idx, test_idx in splits:
        X_train, y_train_log = X.iloc[train_idx], y_log.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_test_level = y_level.iloc[test_idx].values
        test_dates = X.iloc[test_idx].index

        results = fit_har_ols(y_train_log, X_train, cols)
        y_hat_test_log = predict_har_ols(results, X_test, cols)
        factor = holdout_smearing(ols_fit_predict, X_train[cols].values, y_train_log.values)
        rv_forecast = np.exp(y_hat_test_log) * factor

        rows.append(pd.DataFrame({
            "date": test_dates,
            "rv_actual": y_test_level,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
            "smear_factor": factor,
        }))

    oos = pd.concat(rows, ignore_index=True)
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos


def run_walk_forward_lasso(X, y_log, y_level, splits, cols):
    rows = []
    selection_counts = Counter()
    for train_idx, test_idx in splits:
        X_train_raw = X.iloc[train_idx][cols].values
        y_train_log = y_log.iloc[train_idx].values
        X_test_raw = X.iloc[test_idx][cols].values
        y_test_level = y_level.iloc[test_idx].values
        test_dates = X.iloc[test_idx].index

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train_raw)
        X_test = scaler.transform(X_test_raw)

        lasso = LassoCV(cv=TimeSeriesSplit(5), max_iter=10000, random_state=0)
        lasso.fit(X_train, y_train_log)

        nonzero = np.where(lasso.coef_ != 0)[0]
        for i in nonzero:
            selection_counts[cols[i]] += 1

        y_hat_test_log = lasso.predict(X_test)
        factor = holdout_smearing(lasso_fit_predict, X_train_raw, y_train_log)
        rv_forecast = np.exp(y_hat_test_log) * factor

        rows.append(pd.DataFrame({
            "date": test_dates,
            "rv_actual": y_test_level,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
            "smear_factor": factor,
        }))

    oos = pd.concat(rows, ignore_index=True)
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos, selection_counts


def run_walk_forward_rf(X, y_log, y_level, splits, cols, n_estimators=500,
                         min_samples_leaf=5, random_state=0):
    rows = []
    last_importances = None
    for train_idx, test_idx in splits:
        X_train = X.iloc[train_idx][cols].values
        y_train_log = y_log.iloc[train_idx].values
        X_test = X.iloc[test_idx][cols].values
        y_test_level = y_level.iloc[test_idx].values
        test_dates = X.iloc[test_idx].index

        rf = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=None,
            min_samples_leaf=min_samples_leaf, random_state=random_state, n_jobs=-1,
        )
        rf.fit(X_train, y_train_log)

        y_hat_test_log = rf.predict(X_test)
        factor = holdout_smearing(
            rf_fit_predict, X_train, y_train_log,
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        rv_forecast = np.exp(y_hat_test_log) * factor

        rows.append(pd.DataFrame({
            "date": test_dates,
            "rv_actual": y_test_level,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
            "smear_factor": factor,
        }))
        last_importances = rf.feature_importances_

    oos = pd.concat(rows, ignore_index=True)
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos, last_importances


def select_xgb_params(X, y_log, y_level, splits, cols, grid=XGB_GRID):
    """
    Task 4.2 -- small fixed-grid hyperparameter selection.
    Chosen ONCE on the first walk-forward training window (not per split --
    that would be 100x slower, and a real forecaster doesn't get 100
    do-overs with hindsight either). Splits that first training window
    90/10 by time (no shuffling) into a fit slice and a validation tail,
    scores each grid config by median QLIKE on the tail, keeps the best.
    """
    train_idx, _ = splits[0]
    n = len(train_idx)
    cut = int(n * 0.9)
    fit_idx = train_idx[:cut]
    val_idx = train_idx[cut:]

    X_fit = X.iloc[fit_idx][cols].values
    y_fit = y_log.iloc[fit_idx].values
    X_val = X.iloc[val_idx][cols].values
    y_val_level = y_level.iloc[val_idx].values

    best_params, best_qlike = None, np.inf
    print("Selecting XGBoost hyperparameters (fixed grid, first training window only):")
    for params in grid:
        factor = holdout_smearing(xgb_fit_predict, X_fit, y_fit, params=params)
        pred_log = xgb_fit_predict(X_fit, y_fit, X_val, params)
        pred_level = np.exp(pred_log) * factor
        score = float(np.median(qlike_loss(y_val_level, pred_level)))
        print(f"  {params} -> val median QLIKE = {score:.4f}")

        if score < best_qlike:
            best_qlike = score
            best_params = params

    print(f"Selected: {best_params}  (val median QLIKE = {best_qlike:.4f})")
    return best_params


def run_walk_forward_xgb(X, y_log, y_level, splits, cols, params):
    rows = []
    last_importances = None
    for train_idx, test_idx in splits:
        X_train = X.iloc[train_idx][cols].values
        y_train_log = y_log.iloc[train_idx].values
        X_test = X.iloc[test_idx][cols].values
        y_test_level = y_level.iloc[test_idx].values
        test_dates = X.iloc[test_idx].index

        model = XGBRegressor(**params, subsample=0.8, colsample_bytree=0.8,
                              random_state=0, n_jobs=-1, verbosity=0)
        model.fit(X_train, y_train_log)

        y_hat_test_log = model.predict(X_test)
        factor = holdout_smearing(xgb_fit_predict, X_train, y_train_log, params=params)
        rv_forecast = np.exp(y_hat_test_log) * factor

        rows.append(pd.DataFrame({
            "date": test_dates,
            "rv_actual": y_test_level,
            "rv_forecast": rv_forecast,
            "log_rv_pred_raw": y_hat_test_log,
            "smear_factor": factor,
        }))
        last_importances = model.feature_importances_

    oos = pd.concat(rows, ignore_index=True)
    oos["qlike"] = qlike_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    oos["mse"] = mse_loss(oos["rv_actual"].values, oos["rv_forecast"].values)
    return oos, last_importances


def report(name, oos):
    print(f"\n{name}:")
    print(f"  OOS QLIKE: mean={oos['qlike'].mean():.4f}  median={oos['qlike'].median():.4f}")
    print(f"  OOS MSE:   mean={oos['mse'].mean():.8f}  median={oos['mse'].median():.8f}")
    sf = oos["smear_factor"]
    print(f"  Smearing factor: median={sf.median():.2f}  min={sf.min():.2f}  max={sf.max():.2f}")


def r_squared(actual, predicted):
    ss_res = np.sum((actual - predicted) ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    return 1 - ss_res / ss_tot


def df_to_markdown_table(df):
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [header, sep]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")
    HAR_X_COLS = list(features.columns)

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    dates = X.index
    splits = list(walk_forward_splits(dates, min_train_end="2017-12-31", test_freq=22))

    print("Running HAR-RV...")
    har_rv_oos = run_walk_forward(X, y_log, y_level, splits, HAR_RV_COLS)
    report("HAR-RV", har_rv_oos)
    har_rv_oos.to_parquet(TABLES_DIR / "har_rv_predictions.parquet")

    print("\nRunning HAR-X...")
    har_x_oos = run_walk_forward(X, y_log, y_level, splits, HAR_X_COLS)
    report("HAR-X", har_x_oos)
    har_x_oos.to_parquet(TABLES_DIR / "har_x_predictions.parquet")

    print("\nRunning LASSO...")
    lasso_oos, selection_counts = run_walk_forward_lasso(X, y_log, y_level, splits, HAR_X_COLS)
    report("LASSO", lasso_oos)
    lasso_oos.to_parquet(TABLES_DIR / "lasso_predictions.parquet")
    print("LASSO feature selection frequency (out of 100 splits):")
    for feat, count in selection_counts.most_common():
        print(f"  {feat}: {count}")

    week3_table = pd.DataFrame([
        {"model": "HAR-RV", "qlike_mean": har_rv_oos["qlike"].mean(), "qlike_median": har_rv_oos["qlike"].median(),
         "mse_mean": har_rv_oos["mse"].mean(), "mse_median": har_rv_oos["mse"].median()},
        {"model": "HAR-X", "qlike_mean": har_x_oos["qlike"].mean(), "qlike_median": har_x_oos["qlike"].median(),
         "mse_mean": har_x_oos["mse"].mean(), "mse_median": har_x_oos["mse"].median()},
        {"model": "LASSO", "qlike_mean": lasso_oos["qlike"].mean(), "qlike_median": lasso_oos["qlike"].median(),
         "mse_mean": lasso_oos["mse"].mean(), "mse_median": lasso_oos["mse"].median()},
    ])
    print("\nWeek 3 results table:")
    print(week3_table.to_string(index=False))
    week3_table.to_csv(TABLES_DIR / "week3_results.csv", index=False)
    with open(TABLES_DIR / "week3_results.md", "w") as f:
        f.write(df_to_markdown_table(week3_table))

    var_log_chisq1 = np.pi ** 2 / 2
    var_log_rv_actual = np.var(np.log(rv_target["RV"].values + 1e-8))
    max_possible_r2 = 1 - var_log_chisq1 / var_log_rv_actual
    print(f"\nNoise ceiling check: Var(log RV), full sample = {var_log_rv_actual:.4f}")
    print(f"Theoretical max R² given the squared-return proxy's own noise: {max_possible_r2:.4f}")

    for name, oos in [("HAR-RV", har_rv_oos), ("HAR-X", har_x_oos), ("LASSO", lasso_oos)]:
        log_actual = np.log(oos["rv_actual"].values + 1e-8)
        log_pred = oos["log_rv_pred_raw"].values
        r2 = r_squared(log_actual, log_pred)
        print(f"{name} R² (raw log-RV fit) = {r2:.4f}  (ceiling: {max_possible_r2:.4f})")

    print("\nRunning Random Forest (slower -- 500 trees x 100 splits, expect a few minutes) ...")
    rf_oos, rf_importances = run_walk_forward_rf(X, y_log, y_level, splits, HAR_X_COLS)
    report("Random Forest", rf_oos)
    rf_oos.to_parquet(TABLES_DIR / "rf_predictions.parquet")

    rf_log_actual = np.log(rf_oos["rv_actual"].values + 1e-8)
    rf_log_pred = rf_oos["log_rv_pred_raw"].values
    rf_r2 = r_squared(rf_log_actual, rf_log_pred)
    print(f"R² (raw log-RV fit) = {rf_r2:.4f}  (ceiling: {max_possible_r2:.4f})")

    rf_imp = pd.Series(rf_importances, index=HAR_X_COLS).sort_values(ascending=False)
    print("\nRF feature importances (final split, top 10):")
    print(rf_imp.head(10).to_string())

    print("\nSelecting XGBoost hyperparameters (small fixed grid, no Optuna) ...")
    best_xgb_params = select_xgb_params(X, y_log, y_level, splits, HAR_X_COLS)

    print("\nRunning XGBoost (100 splits, fixed params) ...")
    xgb_oos, xgb_importances = run_walk_forward_xgb(X, y_log, y_level, splits, HAR_X_COLS, best_xgb_params)
    report("XGBoost", xgb_oos)
    xgb_oos.to_parquet(TABLES_DIR / "xgb_predictions.parquet")

    xgb_log_actual = np.log(xgb_oos["rv_actual"].values + 1e-8)
    xgb_log_pred = xgb_oos["log_rv_pred_raw"].values
    xgb_r2 = r_squared(xgb_log_actual, xgb_log_pred)
    print(f"R² (raw log-RV fit) = {xgb_r2:.4f}  (ceiling: {max_possible_r2:.4f})")

    xgb_imp = pd.Series(xgb_importances, index=HAR_X_COLS).sort_values(ascending=False)
    print("\nXGBoost feature importances (final split, top 10):")
    print(xgb_imp.head(10).to_string())

    # Ablation (student decision 2026-09-16): the same XGBoost procedure on the
    # 3 S&P 500 columns only. XGBoost vs this model isolates what the 15
    # intermarket columns add inside a tree model.
    print("\nSelecting XGBoost hyperparameters for the S&P-only ablation (same grid, same rule) ...")
    best_xgb_spx_params = select_xgb_params(X, y_log, y_level, splits, HAR_RV_COLS)

    print("\nRunning XGBoost on the 3 S&P 500 columns only (100 splits) ...")
    xgb_spx_oos, _ = run_walk_forward_xgb(X, y_log, y_level, splits, HAR_RV_COLS, best_xgb_spx_params)
    report("XGBoost (S&P lags only)", xgb_spx_oos)
    xgb_spx_oos.to_parquet(TABLES_DIR / "xgb_spx_predictions.parquet")

    xgb_spx_log_actual = np.log(xgb_spx_oos["rv_actual"].values + 1e-8)
    xgb_spx_r2 = r_squared(xgb_spx_log_actual, xgb_spx_oos["log_rv_pred_raw"].values)
    print(f"R2 (raw log-RV fit) = {xgb_spx_r2:.4f}  (ceiling: {max_possible_r2:.4f})")

    with open(TABLES_DIR / "xgb_best_params.json", "w") as f:
        json.dump({"all_18_columns": best_xgb_params,
                   "sp500_3_columns": best_xgb_spx_params}, f, indent=2)
    print(f"\nSaved XGBoost settings -> {TABLES_DIR / 'xgb_best_params.json'}")