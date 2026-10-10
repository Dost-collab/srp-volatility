"""
Task 4.3 - merge all saved OOS predictions into one results table.
Reads only the already-saved *_predictions.parquet files. No retraining.
Update 2026-09-16: adds the S&P-only XGBoost ablation row, and small numbers
(the MSE columns) are now written in scientific notation instead of 0.0000.
Evaluation is out-of-sample only; in-sample QLIKE was cut (student decision
2026-09-16).
Update 2026-09-21: adds the POST-HOC "HAR-RV + VIX" decomposition row
(decompose_vix.py), chosen after seeing the pre-specified results.
Update 2026-10-08: adds the POST-HOC "HAR-X ex-VIX" row (decompose_novix.py),
requested in the draft-7 review: HAR-X without the three VIX columns.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Noise ceiling derived in Task 3.6: Var(log Z_t) = pi^2/2 for RV_t = sigma_t^2 * Z_t,
# Z_t ~ chi-sq(1). Max achievable R^2 on log-RV given this proxy's own noise.
NOISE_CEILING_R2 = 0.1737

# Epsilon must match the one used when log-RV was first computed (Task 2.4).
LOG_EPS = 1e-8

# Repo root = parent of the folder this script lives in (src/).
REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "reports" / "tables"

# Model ladder order, locked in the 7-week plan, plus the ablation row.
MODEL_FILES = {
    "HAR-RV": "har_rv_predictions.parquet",
    "HAR-X": "har_x_predictions.parquet",
    "LASSO": "lasso_predictions.parquet",
    "Random Forest": "rf_predictions.parquet",
    "XGBoost": "xgb_predictions.parquet",
    "XGBoost (S&P only)": "xgb_spx_predictions.parquet",
    "HAR-RV + VIX (post-hoc)": "har_vix_predictions.parquet",
    "HAR-X ex-VIX (post-hoc)": "har_novix_predictions.parquet",
}

REQUIRED_COLUMNS = {"date", "rv_actual", "rv_forecast", "log_rv_pred_raw", "qlike", "mse"}


def load_predictions(name: str, filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"{name}: expected file not found at {path}")
    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing expected columns {missing} in {filename}")
    return df.sort_values("date").reset_index(drop=True)


def compute_row(name: str, df: pd.DataFrame) -> dict:
    log_rv_actual = np.log(df["rv_actual"] + LOG_EPS)
    ss_res = np.sum((log_rv_actual - df["log_rv_pred_raw"]) ** 2)
    ss_tot = np.sum((log_rv_actual - log_rv_actual.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot

    return {
        "Model": name,
        "OOS QLIKE (median)": df["qlike"].median(),
        "OOS QLIKE (mean)": df["qlike"].mean(),
        "OOS MSE (median)": df["mse"].median(),
        "OOS MSE (mean)": df["mse"].mean(),
        "Raw log-RV R2": r2,
        "% of noise ceiling": 100 * r2 / NOISE_CEILING_R2,
        "Smearing factor (median)": df["smear_factor"].median(),
    }


def fmt(v):
    """4 decimals normally; scientific notation for tiny or huge numbers."""
    if not isinstance(v, (float, np.floating)):
        return str(v)
    if v != 0 and (abs(v) < 0.001 or abs(v) >= 1e6):
        return f"{v:.3e}"
    return f"{v:.4f}"


def main():
    loaded = {name: load_predictions(name, fname) for name, fname in MODEL_FILES.items()}

    # Sanity check: every model must be evaluated on the exact same OOS dates.
    # If this fails, the comparison across models is meaningless even though
    # nothing here would otherwise crash or look wrong.
    reference_dates = loaded["HAR-RV"]["date"].reset_index(drop=True)
    for name, df in loaded.items():
        these_dates = df["date"].reset_index(drop=True)
        assert len(these_dates) == len(reference_dates), (
            f"{name} has {len(these_dates)} OOS rows, HAR-RV has {len(reference_dates)}. "
            "Row counts must match before comparing models."
        )
        assert (these_dates == reference_dates).all(), (
            f"{name}'s OOS dates do not match HAR-RV's OOS dates exactly."
        )

    rows = [compute_row(name, df) for name, df in loaded.items()]
    results = pd.DataFrame(rows)

    har_rv_median_qlike = results.loc[results["Model"] == "HAR-RV", "OOS QLIKE (median)"].iloc[0]
    har_rv_mean_qlike = results.loc[results["Model"] == "HAR-RV", "OOS QLIKE (mean)"].iloc[0]
    results["% QLIKE improvement vs HAR-RV (median)"] = (
        100 * (har_rv_median_qlike - results["OOS QLIKE (median)"]) / har_rv_median_qlike
    )
    results["% QLIKE improvement vs HAR-RV (mean)"] = (
        100 * (har_rv_mean_qlike - results["OOS QLIKE (mean)"]) / har_rv_mean_qlike
    )

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / "final_results.csv"
    md_path = TABLES_DIR / "final_results.md"

    results.to_csv(csv_path, index=False)

    # Build markdown table by hand (no extra dependency like tabulate).
    cols = list(results.columns)
    lines = ["# Final Results - 5 Models + 3 Ablation/Decomposition Models (Task 4.3)", "",
             f"Out-of-sample only: {len(reference_dates)} days, "
             f"{reference_dates.iloc[0].date()} to {reference_dates.iloc[-1].date()}. "
             "Log features; VIX as implied variance. The post-hoc rows were added "
             "after seeing the pre-specified results.", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in results.iterrows():
        lines.append("| " + " | ".join(fmt(row[c]) for c in cols) + " |")
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()