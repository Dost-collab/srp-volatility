"""
Task 4.4 - Diebold-Mariano tests on QLIKE loss differentials.
Uses the qlike column already saved in each model's *_predictions.parquet
file (same inputs as Task 4.3). No retraining.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
TABLES_DIR = REPO_ROOT / "reports" / "tables"

MODEL_FILES = {
    "HAR-RV": "har_rv_predictions.parquet",
    "HAR-X": "har_x_predictions.parquet",
    "LASSO": "lasso_predictions.parquet",
    "Random Forest": "rf_predictions.parquet",
    "XGBoost": "xgb_predictions.parquet",
}

# (baseline, challenger) pairs. A positive mean loss differential means
# the CHALLENGER has lower QLIKE (is better).
COMPARISONS = [
    ("HAR-RV", "HAR-X"),
    ("HAR-X", "LASSO"),
    ("HAR-X", "Random Forest"),
    ("HAR-X", "XGBoost"),
]

# HAR-RV is nested inside HAR-X (HAR-RV = HAR-X with intermarket
# coefficients forced to zero). Clark & West (2007): plain DM can
# over-reject in this case. Flag it, don't hide it.
NESTED_PAIRS = {("HAR-RV", "HAR-X")}


def load_qlike(name, filename):
    path = TABLES_DIR / filename
    df = pd.read_parquet(path)[["date", "qlike"]].rename(columns={"qlike": name})
    return df


def newey_west_long_run_variance(d, lags):
    """Newey-West HAC variance of the mean of d, using Bartlett weights."""
    t = len(d)
    d_centered = d - d.mean()
    gamma0 = np.sum(d_centered ** 2) / t
    variance = gamma0
    for lag in range(1, lags + 1):
        gamma_lag = np.sum(d_centered[lag:] * d_centered[:-lag]) / t
        weight = 1 - lag / (lags + 1)
        variance += 2 * weight * gamma_lag
    return variance


def diebold_mariano(loss_baseline, loss_challenger):
    d = loss_baseline.values - loss_challenger.values
    t = len(d)
    # Newey-West automatic bandwidth (Newey & West, 1994 rule of thumb).
    lags = max(1, int(np.floor(4 * (t / 100) ** (2 / 9))))
    long_run_var = newey_west_long_run_variance(d, lags)
    dm_stat = d.mean() / np.sqrt(long_run_var / t)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
    return dm_stat, p_value, lags, d.mean()


def main():
    loaded = {name: load_qlike(name, fname) for name, fname in MODEL_FILES.items()}

    rows = []
    for baseline, challenger in COMPARISONS:
        merged = loaded[baseline].merge(loaded[challenger], on="date")
        assert len(merged) > 0, f"No overlapping dates between {baseline} and {challenger}"

        dm_stat, p_value, lags, mean_diff = diebold_mariano(
            merged[baseline], merged[challenger]
        )

        significant = "yes" if p_value < 0.05 else "no"
        better = challenger if mean_diff > 0 else baseline

        rows.append({
            "Baseline": baseline,
            "Challenger": challenger,
            "Mean QLIKE diff (baseline - challenger)": mean_diff,
            "DM statistic": dm_stat,
            "p-value": p_value,
            "NW lags used": lags,
            "Significant at 5%": significant,
            "Better model (by sign)": better,
            "Nested comparison (caveat applies)": "yes" if (baseline, challenger) in NESTED_PAIRS else "no",
        })

    results = pd.DataFrame(rows)

    csv_path = TABLES_DIR / "dm_tests.csv"
    md_path = TABLES_DIR / "dm_tests.md"
    results.to_csv(csv_path, index=False)

    cols = list(results.columns)
    lines = ["# Diebold-Mariano Tests (Task 4.4)", "",
             "QLIKE loss differential, Newey-West HAC-adjusted standard errors.", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in results.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            cells.append(f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "**Caveat:** the HAR-RV vs HAR-X comparison is a nested-model "
        "comparison (HAR-RV is HAR-X with the intermarket coefficients set "
        "to zero). Clark and West (2007) show the standard DM test can "
        "over-reject in this case. Treat that row's p-value as indicative, "
        "not definitive, and say so explicitly in Chapter 5."
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()