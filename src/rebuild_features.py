"""
src/rebuild_features.py
Task 2.5 (revised 2026-09-16) - the final HAR-X feature matrix used by all models.

Two changes from the original data.py features (student decisions 2026-09-16):
1. Logs on both sides, as specified in Task 1.3. Every feature is
   log(average + 1e-8): average over 1/5/22 days first, then take the log.
   1e-8 is the same epsilon used for the log-RV target (Task 2.4).
2. VIX enters as its LEVEL, converted to implied daily variance
   (VIX/100)^2 / 252, instead of its squared daily log change. VIX is itself
   the market's 30-day volatility forecast; this puts it in the same units
   as the realized-variance features.

Nothing is downloaded: it reads the saved returns.parquet and prices.parquet,
so the underlying data is identical to the earlier runs.
Pipeline order: data.py -> rebuild_features.py -> models.py ->
build_final_table.py -> dm_test.py -> shap_analysis.py
"""
import shutil
import numpy as np
import pandas as pd
from pathlib import Path

from data import build_har_features, compute_asset_rv

PROCESSED = Path("data/processed")
TABLES = Path("reports/tables")
FEATURES_PATH = PROCESSED / "features_har_x.parquet"
LEVELS_BACKUP = PROCESSED / "features_har_x_levels.parquet"
PRED_BACKUP_DIR = TABLES / "level_features_2026-09-16"
LOG_EPS = 1e-8


if __name__ == "__main__":
    # 1. Back up the level-feature results once. An existing backup is never overwritten.
    if not LEVELS_BACKUP.exists():
        shutil.copy2(FEATURES_PATH, LEVELS_BACKUP)
        print(f"Backed up level features -> {LEVELS_BACKUP}")
    if not PRED_BACKUP_DIR.exists():
        PRED_BACKUP_DIR.mkdir(parents=True)
        for f in sorted(TABLES.glob("*_predictions.parquet")):
            shutil.copy2(f, PRED_BACKUP_DIR / f.name)
            print(f"Backed up {f.name} -> {PRED_BACKUP_DIR}")

    returns = pd.read_parquet(PROCESSED / "returns.parquet")
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    levels_old = pd.read_parquet(LEVELS_BACKUP)

    # 2. Inputs: squared daily returns, except VIX = implied daily variance from its level
    asset_rv = compute_asset_rv(returns)
    vix_level = prices["^VIX"].reindex(returns.index)
    assert vix_level.notna().all() and (vix_level > 0).all(), "VIX level missing or not positive."
    asset_rv["^VIX"] = (vix_level / 100) ** 2 / 252

    # 3. Daily / weekly / monthly averages (same function as before), then the log
    levels_new = build_har_features(asset_rv)
    features = np.log(levels_new + LOG_EPS)

    # 4. Checks: same rows and columns as before, no bad values, and the 15
    #    non-VIX columns are exactly log(old level + eps)
    assert list(features.columns) == list(levels_old.columns), "Column names or order changed."
    assert features.index.equals(levels_old.index), "Rows (dates) changed."
    assert np.isfinite(features.values).all(), "Non-finite values in the log features."
    non_vix = [c for c in features.columns if not c.startswith("^VIX")]
    gap = np.abs(features[non_vix].values - np.log(levels_old[non_vix].values + LOG_EPS)).max()
    print(f"Check - non-VIX columns vs log(old levels): max gap {gap:.1e}")
    assert gap < 1e-9, "Non-VIX columns do not match log(old levels)."
    d = features.index[100]
    expected = np.log((prices.loc[d, "^VIX"] / 100) ** 2 / 252 + LOG_EPS)
    assert abs(features.loc[d, "^VIX_d"] - expected) < 1e-9, "VIX_d is not log implied variance."
    print(f"Check - VIX_d on {d.date()}: VIX={prices.loc[d, '^VIX']:.2f} -> {features.loc[d, '^VIX_d']:.4f} (ok)")

    features.to_parquet(FEATURES_PATH)
    print(f"\nSaved log features -> {FEATURES_PATH}  shape={features.shape}")
    print(f"Dates: {features.index[0].date()} to {features.index[-1].date()}")

    floor = np.log(LOG_EPS)
    at_floor = 100 * (features <= floor + 1e-6).mean()
    print("\n% of days at the log floor (exact-zero change, mostly holidays):")
    print(at_floor[at_floor > 0].round(2).to_string())
    print("\nFeature summary (log units):")
    print(features.describe().T[["mean", "std", "min", "max"]].round(2).to_string())