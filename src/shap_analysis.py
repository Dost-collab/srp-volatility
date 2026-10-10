"""
src/shap_analysis.py
Task 4.6 - SHAP attribution for XGBoost (bar plot only; beeswarm cut 2026-09-07).

One XGBoost model is fit on the first walk-forward training window
(2000 to 2017-12-29) with the settings selected in Task 4.2. It is the
same model that made the first block of out-of-sample forecasts in
reports/tables/xgb_predictions.parquet (Check 1 below proves this).
SHAP values are then computed for every out-of-sample row (2018 onward).

Units: SHAP values explain the raw log-RV prediction, before the
smearing factor. The smearing factor adds the same constant to every
log forecast, so it does not change any feature's SHAP value.

TreeSHAP (Lundberg et al. 2020) is computed with XGBoost's built-in
routine (pred_contribs=True).
Update 2026-09-16: features are logs and VIX is its level as implied
variance (rebuild_features.py). XGBoost settings are read from
xgb_best_params.json, written by models.py, so they cannot drift apart.
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import XGBRegressor, DMatrix

from evaluate import walk_forward_splits, build_modeling_dataset

FIG_DIR = Path("reports/figures/shap")
TABLES_DIR = Path("reports/tables")

ASSET_NAMES = {"^GSPC": "S&P 500", "GC=F": "Gold", "CL=F": "WTI oil",
               "DX-Y.NYB": "Dollar index", "^TNX": "10Y yield", "^VIX": "VIX level"}
LAG_NAMES = {"d": "daily", "w": "weekly", "m": "monthly"}
COLOR_SPX = "#2a78d6"
COLOR_INTER = "#eb6834"


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet("data/processed/features_har_x.parquet")
    rv_target = pd.read_parquet("data/processed/rv_target.parquet")
    cols = list(features.columns)

    X, y_log, y_level = build_modeling_dataset(features, rv_target)
    splits = list(walk_forward_splits(X.index, min_train_end="2017-12-31", test_freq=22))
    train_idx, first_test_idx = splits[0]
    oos_idx = np.arange(train_idx[-1] + 1, len(X))

    X_train = X.iloc[train_idx][cols].values
    y_train = y_log.iloc[train_idx].values
    X_oos = X.iloc[oos_idx][cols].values
    train_dates = X.index[train_idx]
    oos_dates = X.index[oos_idx]
    print(f"Train: {train_dates[0].date()} to {train_dates[-1].date()} ({len(train_idx)} rows)")
    print(f"OOS:   {oos_dates[0].date()} to {oos_dates[-1].date()} ({len(oos_idx)} rows)")
    assert train_dates[-1] < oos_dates[0], "Look-ahead: training overlaps the OOS period!"

    # Settings selected in Task 4.2 (saved by models.py). All other settings
    # below must stay identical to run_walk_forward_xgb in models.py.
    with open(TABLES_DIR / "xgb_best_params.json") as f:
        best_params = json.load(f)["all_18_columns"]
    print(f"XGBoost settings: {best_params}")

    model = XGBRegressor(**best_params, subsample=0.8, colsample_bytree=0.8,
                         random_state=0, n_jobs=-1, verbosity=0)
    model.fit(X_train, y_train)

    # Check 1: this is the same model the walk-forward run used for its first block
    wf = pd.read_parquet(TABLES_DIR / "xgb_predictions.parquet")
    n_first = len(first_test_idx)
    wf_dates = list(pd.to_datetime(wf["date"]).dt.date.iloc[:n_first])
    assert wf_dates == list(X.index[first_test_idx].date), "Date mismatch with xgb_predictions."
    my_pred = model.predict(X.iloc[first_test_idx][cols].values)
    gap1 = np.abs(my_pred - wf["log_rv_pred_raw"].values[:n_first]).max()
    print(f"Check 1 - max gap vs walk-forward block 1 ({n_first} days): {gap1:.2e}")
    assert gap1 < 1e-4, "This model is not the one used in the walk-forward run."

    # SHAP values: one row per OOS day, one column per feature, plus a last
    # column holding the base value (the model's starting point)
    contribs = model.get_booster().predict(DMatrix(X_oos), pred_contribs=True)
    assert contribs.shape == (len(oos_idx), len(cols) + 1), f"Unexpected shape {contribs.shape}"
    shap_values = contribs[:, :-1].astype(float)
    base_value = float(contribs[0, -1])

    # Check 2: base value + SHAP values must add up to the prediction, every day
    gap2 = np.abs(contribs.sum(axis=1) - model.predict(X_oos)).max()
    print(f"Check 2 - max additivity gap: {gap2:.2e}  (base value = {base_value:.3f} log-RV)")
    assert gap2 < 1e-3, "SHAP values do not add up to the prediction."

    # Table: mean absolute SHAP per feature
    table = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
    table["asset"] = table["feature"].str.rsplit("_", n=1).str[0]
    table["lag"] = table["feature"].str.rsplit("_", n=1).str[1]
    table["group"] = np.where(table["asset"] == "^GSPC", "S&P 500 own lags", "Intermarket")
    table["share_pct"] = 100 * table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    table = table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table.to_csv(TABLES_DIR / "shap_mean_abs.csv", index=False)

    print("\nMean |SHAP| by feature (log-RV units):")
    print(table[["rank", "feature", "mean_abs_shap", "share_pct"]].round(4).to_string(index=False))
    print("\nShare of total mean |SHAP| by group (%):")
    print(table.groupby("group")["share_pct"].sum().round(1).to_string())
    print("\nShare of total mean |SHAP| by asset (%):")
    print(table.groupby("asset")["share_pct"].sum().sort_values(ascending=False).round(1).to_string())
    n_inter = int((table["group"].head(10) == "Intermarket").sum())
    print(f"\nIntermarket features in the top 10: {n_inter}")

    # Bar plot: largest at the top, colour (and hatching, for print) by group
    plot_df = table.iloc[::-1].reset_index(drop=True)
    labels = [f"{ASSET_NAMES[a]} ({LAG_NAMES[g]})" for a, g in zip(plot_df["asset"], plot_df["lag"])]
    values = plot_df["mean_abs_shap"].values
    is_spx = (plot_df["group"] == "S&P 500 own lags").values
    ypos = np.arange(len(plot_df))

    plt.rcParams["hatch.linewidth"] = 0.6
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.barh(ypos[is_spx], values[is_spx], height=0.72, color=COLOR_SPX,
            label="S&P 500 own lags")
    ax.barh(ypos[~is_spx], values[~is_spx], height=0.72, color=COLOR_INTER,
            hatch="///", edgecolor="white", linewidth=0,
            label="Intermarket (gold, oil, dollar, 10Y yield, VIX level)")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean |SHAP value| (average push on the log-variance forecast)")
    ax.set_title(f"XGBoost feature attribution, out-of-sample "
                 f"{oos_dates[0].year}-{oos_dates[-1].year}", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.09), ncol=2, frameon=False)
    fig.tight_layout()
    out_path = FIG_DIR / "shap_bar_xgb.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved -> {out_path}")
    print(f"Saved -> {TABLES_DIR / 'shap_mean_abs.csv'}")