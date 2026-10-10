"""
src/decompose_novix.py
POST-HOC model "HAR-X ex-VIX", requested in the draft-7 review (2026-10-08),
after all pre-specified results and the HAR-RV + VIX decomposition were seen.

Question: does the intermarket block help WITHOUT VIX? This is HAR-X minus its
three VIX columns: OLS on 15 columns (3 S&P 500 lags + gold, oil, dollar and
10Y yield, each daily/weekly/monthly). If it beats HAR-RV, the intermarket gain
does not rest on VIX alone. If it does not, VIX is the likely source of HAR-X's
gain over HAR-RV.

Same walk-forward splits and holdout smearing as HAR-RV and HAR-X
(run_walk_forward in models.py). Its two DM comparisons (vs HAR-RV, vs HAR-X)
are post-hoc and nested; Bonferroni over all 10 tests is 0.05/10 = 0.005.
"""
import numpy as np
import pandas as pd

from evaluate import walk_forward_splits, build_modeling_dataset
from models import run_walk_forward, report, r_squared, HAR_RV_COLS, TABLES_DIR

NOVIX_COLS = HAR_RV_COLS + ["GC=F_d", "GC=F_w", "GC=F_m", "CL=F_d", "CL=F_w", "CL=F_m", "DX-Y.NYB_d", "DX-Y.NYB_w", "DX-Y.NYB_m", "^TNX_d", "^TNX_w", "^TNX_m"]
NOISE_CEILING_R2 = 0.1737


if __name__ == "__main__":
    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")
    assert all(c in features.columns for c in NOVIX_COLS), "Missing S&P or VIX columns."

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))

    # Check: the same function, splits and data reproduce the saved HAR-RV results exactly
    ref = pd.read_parquet(TABLES_DIR / "har_rv_predictions.parquet")
    check = run_walk_forward(X, y_log, y_level, splits, HAR_RV_COLS)
    gap = np.abs(check["qlike"].values - ref["qlike"].values).max()
    print(f"Check - HAR-RV reproduced from the saved file: max QLIKE gap {gap:.1e}")
    assert gap < 1e-9, "Could not reproduce the saved HAR-RV results."
    # TEST: column list = HAR-X minus the 3 VIX columns
    expected = [c for c in features.columns if not c.startswith("^VIX")]
    assert len(NOVIX_COLS) == 15, f"Expected 15 columns, got {len(NOVIX_COLS)}"
    assert not any(c.startswith("^VIX") for c in NOVIX_COLS), "A VIX column slipped in."
    assert sorted(NOVIX_COLS) == sorted(expected), f"Typo or missing: {set(expected) ^ set(NOVIX_COLS)}"
    ref_x = pd.read_parquet(TABLES_DIR / "har_x_predictions.parquet")
    check_x = run_walk_forward(X, y_log, y_level, splits, list(features.columns))
    gap_x = np.abs(check_x["qlike"].values - ref_x["qlike"].values).max()
    print(f"Check - HAR-X reproduced from the saved file: max QLIKE gap {gap_x:.1e}")
    assert gap_x < 1e-9, "Could not reproduce the saved HAR-X results."

    print(f"\nRunning HAR-X ex-VIX (post-hoc), columns: {NOVIX_COLS}")
    oos = run_walk_forward(X, y_log, y_level, splits, NOVIX_COLS)
    report("HAR-X ex-VIX (post-hoc)", oos)
    r2 = r_squared(np.log(oos["rv_actual"].values + 1e-8), oos["log_rv_pred_raw"].values)
    print(f"R2 (raw log-RV fit) = {r2:.4f}  (ceiling: {NOISE_CEILING_R2:.4f})")

    assert len(oos) == len(ref) and (oos["date"].values == ref["date"].values).all(), \
        "OOS dates differ from HAR-RV's."
    oos.to_parquet(TABLES_DIR / "har_novix_predictions.parquet")
    print(f"\nSaved -> {TABLES_DIR / 'har_novix_predictions.parquet'}")