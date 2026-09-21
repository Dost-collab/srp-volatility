"""
src/decompose_vix.py
POST-HOC decomposition model (student decision 2026-09-21, made AFTER seeing the
pre-specified results in commit fcb3052 and the SHAP attribution).

Question: how much of HAR-X's gain over HAR-RV comes from the VIX level alone,
and do gold, oil, the dollar and the 10Y yield add anything beyond VIX?

Model "HAR-RV + VIX": OLS on 6 columns (3 S&P 500 lags + 3 VIX-level lags), run
through exactly the same walk-forward splits and holdout smearing as HAR-RV and
HAR-X (run_walk_forward in models.py). Its DM tests are post-hoc and labelled as
such in dm_tests.md; read their p-values more cautiously than the six
pre-specified comparisons.
"""
import numpy as np
import pandas as pd

from evaluate import walk_forward_splits, build_modeling_dataset
from models import run_walk_forward, report, r_squared, HAR_RV_COLS, TABLES_DIR

VIX_COLS = ["^VIX_d", "^VIX_w", "^VIX_m"]
HAR_VIX_COLS = HAR_RV_COLS + VIX_COLS
NOISE_CEILING_R2 = 0.1737


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")
    assert all(c in features.columns for c in HAR_VIX_COLS), "Missing S&P or VIX columns."

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))

    # Check: the same function, splits and data reproduce the saved HAR-RV results exactly
    ref = pd.read_parquet(TABLES_DIR / "har_rv_predictions.parquet")
    check = run_walk_forward(X, y_log, y_level, splits, HAR_RV_COLS)
    gap = np.abs(check["qlike"].values - ref["qlike"].values).max()
    print(f"Check - HAR-RV reproduced from the saved file: max QLIKE gap {gap:.1e}")
    assert gap < 1e-9, "Could not reproduce the saved HAR-RV results."

    print(f"\nRunning HAR-RV + VIX (post-hoc), columns: {HAR_VIX_COLS}")
    oos = run_walk_forward(X, y_log, y_level, splits, HAR_VIX_COLS)
    report("HAR-RV + VIX (post-hoc)", oos)
    r2 = r_squared(np.log(oos["rv_actual"].values + 1e-8), oos["log_rv_pred_raw"].values)
    print(f"R2 (raw log-RV fit) = {r2:.4f}  (ceiling: {NOISE_CEILING_R2:.4f})")

    assert len(oos) == len(ref) and (oos["date"].values == ref["date"].values).all(), \
        "OOS dates differ from HAR-RV's."
    oos.to_parquet(TABLES_DIR / "har_vix_predictions.parquet")
    print(f"\nSaved -> {TABLES_DIR / 'har_vix_predictions.parquet'}")