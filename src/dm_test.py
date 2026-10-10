"""
Task 4.4 - Diebold-Mariano tests on QLIKE loss differentials.
Uses the qlike column already saved in each model's *_predictions.parquet
file (same inputs as Task 4.3). No retraining.
Update 2026-09-16: two pre-specified ablation comparisons added (decided
before the rerun, not after seeing results), and the nested-model caveat
text corrected (standard DM is typically conservative for nested models,
not over-rejecting).
Update 2026-09-21: two POST-HOC rows for the HAR-RV + VIX decomposition model
(decompose_vix.py), added after seeing the pre-specified results. They are
flagged in their own column and in the notes.
Update 2026-10-08: two more POST-HOC rows for "HAR-X ex-VIX" (decompose_novix.py),
requested in the draft-7 review. They test whether gold, oil, the dollar and the
10Y yield help without VIX, and whether VIX adds anything on top of those four.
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
    "XGBoost (S&P only)": "xgb_spx_predictions.parquet",
    "HAR-RV + VIX": "har_vix_predictions.parquet",
    "HAR-X ex-VIX": "har_novix_predictions.parquet",
}

# (baseline, challenger) pairs. A positive mean loss differential means
# the CHALLENGER has lower QLIKE (is better).
COMPARISONS = [
    ("HAR-RV", "HAR-X"),
    ("HAR-X", "LASSO"),
    ("HAR-X", "Random Forest"),
    ("HAR-X", "XGBoost"),
    # Ablation: does the intermarket block help INSIDE a tree model?
    ("XGBoost (S&P only)", "XGBoost"),
    # Ablation: does tree flexibility help with S&P information only?
    ("HAR-RV", "XGBoost (S&P only)"),
    # POST-HOC decomposition (added 2026-09-21, after seeing the results above):
    # does the VIX level help, and do the other four assets add anything beyond it?
    ("HAR-RV", "HAR-RV + VIX"),
    ("HAR-RV + VIX", "HAR-X"),
    # POST-HOC (added 2026-10-08, draft-7 review): do the four non-VIX markets
    # help on their own, and does VIX add anything beyond them?
    ("HAR-RV", "HAR-X ex-VIX"),
    ("HAR-X ex-VIX", "HAR-X"),
]
POST_HOC_PAIRS = {("HAR-RV", "HAR-RV + VIX"), ("HAR-RV + VIX", "HAR-X"),
                  ("HAR-RV", "HAR-X ex-VIX"), ("HAR-X ex-VIX", "HAR-X")}

# Nested pairs: the smaller model uses a subset of the larger model's
# inputs (HAR-RV = HAR-X with the intermarket coefficients set to zero;
# the S&P-only XGBoost drops the 15 intermarket columns). Under nesting the
# DM statistic's distribution is non-standard (Clark & McCracken 2001;
# Clark & West 2007), and the usual test is typically conservative. Flag it.
NESTED_PAIRS = {("HAR-RV", "HAR-X"), ("XGBoost (S&P only)", "XGBoost"),
                ("HAR-RV", "HAR-RV + VIX"), ("HAR-RV + VIX", "HAR-X"),
                ("HAR-RV", "HAR-X ex-VIX"), ("HAR-X ex-VIX", "HAR-X")}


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
            "Pre-specified": "no (post-hoc)" if (baseline, challenger) in POST_HOC_PAIRS else "yes",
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
            if not isinstance(v, (float, np.floating)):
                cells.append(str(v))
            elif c == "p-value" and v < 0.0001:
                cells.append("<0.0001")
            elif v != 0 and abs(v) < 0.001:
                cells.append(f"{v:.3e}")
            else:
                cells.append(f"{v:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "**Caveat (nested rows):** in each row marked nested, the smaller "
        "model uses a subset of the larger model's inputs. Under nesting "
        "the DM statistic does not follow the standard normal distribution "
        "(Clark and McCracken 2001; Clark and West 2007, "
        "whose results are for linear models and squared-error loss), and the "
        "usual test is typically conservative: it can miss a real gain from "
        "the extra inputs. Treat those p-values as indicative, not definitive, "
        "and say so explicitly in Chapter 5."
    )
    lines.append("")
    lines.append(
        "**Post-hoc rows:** the two HAR-RV + VIX comparisons were added after "
        "the six pre-specified comparisons had been run and the SHAP results "
        "seen; the two HAR-X ex-VIX comparisons were added on 2026-10-08 at the "
        "reviewer's request. They describe where HAR-X's gain comes from; they "
        "are not part of the pre-specified test set, so read their p-values more "
        "cautiously (Bonferroni for all 10 tests: 0.05/10 = 0.005)."
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print()
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(results.to_string(index=False))


if __name__ == "__main__":
    main()