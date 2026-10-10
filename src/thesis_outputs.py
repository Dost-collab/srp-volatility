"""
src/thesis_outputs.py
Last data jobs before writing (2026-09-21). Reads saved files only; no models.

1. Sample check for Ch.4: first date of each raw series, why the modelling sample
   starts in October 2000, and which panel dates were dropped when returns were built.
2. Descriptive statistics table for Ch.4 (Task 6.1), over the modelling sample.
3. Figure 1: S&P 500 log-RV target, 2000-2026, crises shaded, OOS start marked.
4. Figure 2: out-of-sample improvement in mean QLIKE over HAR-RV, all 8 models.
   Update 2026-10-08 (draft-7 review): Figure 1 labels say "variance proxy", not
   "realized variance"; Figure 2 includes the post-hoc HAR-X ex-VIX model.
   Significance is reported in dm_tests.md, not as stars: the pre-specified DM tests
   do not share one reference model, and adding extra tests only for a chart would
   be the "fishing for stars" problem from Task 1.2.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from data import load_close, TICKERS

PROCESSED = Path("data/processed")
TABLES = Path("reports/tables")
FIG_DIR = Path("reports/figures/final")
OOS_START = pd.Timestamp("2018-01-02")
CRISES = [("2008-09-01", "2009-06-30", "GFC"), ("2020-02-15", "2020-06-30", "COVID"),
          ("2022-01-01", "2022-12-31", "2022 inflation")]
NAMES = {"^GSPC": "S&P 500", "GC=F": "Gold", "CL=F": "WTI oil",
         "DX-Y.NYB": "Dollar index", "^TNX": "10Y yield", "^VIX": "VIX"}
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#9a9a96"


def describe(series, label, unit):
    s = series.dropna()
    return {"Variable": label, "Unit": unit, "N": len(s), "Mean": s.mean(), "Std": s.std(),
            "Min": s.min(), "Max": s.max(), "Skewness": s.skew(),
            "Excess kurtosis": s.kurt()}


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prices = pd.read_parquet(PROCESSED / "prices.parquet")
    returns = pd.read_parquet(PROCESSED / "returns.parquet")
    rv = pd.read_parquet(PROCESSED / "rv_target.parquet")
    features = pd.read_parquet(PROCESSED / "features_har_x.parquet")

    # 1. Sample check
    print("First date with data, per raw series:")
    for t in TICKERS:
        print(f"  {NAMES[t]:<13} {load_close(t).dropna().index[0].date()}")
    print(f"Price panel (all 6 present):  {prices.index[0].date()}")
    print(f"Returns (first diff):         {returns.index[0].date()}")
    print(f"Features (22-day window full): {features.index[0].date()}")
    dropped = prices.index[1:].difference(returns.index)
    print(f"Panel dates dropped when building returns (non-finite): {len(dropped)}")
    for d in dropped:
        vals = ", ".join(f"{NAMES[c]}={prices.loc[d, c]:.2f}" for c in prices.columns)
        print(f"  {d.date()}  prices: {vals}")

    # 2. Descriptive statistics over the modelling sample
    idx = features.index
    r = returns.reindex(idx)
    rows = [describe(100 * r[t], f"{NAMES[t]} daily log return", "%")
            for t in ["^GSPC", "GC=F", "CL=F", "DX-Y.NYB"]]
    rows.append(describe(100 * r["^TNX"], "10Y yield daily change", "basis points"))
    rows.append(describe(prices["^VIX"].reindex(idx), "VIX level", "index points"))
    rows.append(describe(1e4 * rv["RV"].reindex(idx), "S&P 500 RV (squared daily return)", "%^2"))
    rows.append(describe(rv["log_RV"].reindex(idx), "S&P 500 log-RV (target)", "log units"))
    stats = pd.DataFrame(rows)
    stats.to_csv(TABLES / "descriptive_stats.csv", index=False)
    cols = list(stats.columns)
    lines = ["# Descriptive statistics (Task 6.1)", "",
             f"Modelling sample {idx[0].date()} to {idx[-1].date()}, daily.", "",
             "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in stats.iterrows():
        lines.append("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v)
                                        for v in row.values) + " |")
    (TABLES / "descriptive_stats.md").write_text("\n".join(lines), encoding="utf-8")
    print("\nDescriptive statistics:")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(stats.round(3).to_string(index=False))

    # 3. Figure 1: log-RV target over time
    y = rv["log_RV"].reindex(idx).dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    for start, end, label in CRISES:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="#ececea", zorder=0)
        ax.text(pd.Timestamp(start), 1.0, label, transform=ax.get_xaxis_transform(),
                va="bottom", fontsize=8, color="#52514e")
    ax.plot(y.index, y.values, color=GRAY, linewidth=0.3, alpha=0.6, label="Daily log variance proxy")
    ax.plot(y.index, y.rolling(22).mean(), color=BLUE, linewidth=1.5,
            label="22-day moving average")
    ax.axvline(OOS_START, color="#52514e", linewidth=1)
    ax.text(OOS_START, 0.03, "  out-of-sample from 2018", transform=ax.get_xaxis_transform(),
            fontsize=8, color="#52514e")
    ax.set_ylabel("log(squared return + 1e-8)")
    ax.set_title("S&P 500 daily log variance proxy (squared daily return)", loc="left", pad=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_log_rv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Figure 2: improvement in mean QLIKE over HAR-RV
    res = pd.read_csv(TABLES / "final_results.csv").set_index("Model")
    order = ["HAR-RV", "HAR-X", "LASSO", "Random Forest", "XGBoost",
             "XGBoost (S&P only)", "HAR-RV + VIX (post-hoc)", "HAR-X ex-VIX (post-hoc)"]
    assert set(order) == set(res.index), f"Unexpected models: {sorted(res.index)}"
    imp = res.loc[order, "% QLIKE improvement vs HAR-RV (mean)"]
    trees = {"Random Forest", "XGBoost", "XGBoost (S&P only)"}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ypos = np.arange(len(order))[::-1]
    for yy, name in zip(ypos, order):
        post_hoc = "post-hoc" in name
        ax.barh(yy, imp[name], height=0.6, color=ORANGE if name in trees else BLUE,
                hatch="///" if post_hoc else None, edgecolor="white", linewidth=0)
        label = "baseline" if name == "HAR-RV" else f"{imp[name]:+.1f}%"
        ax.text(imp[name] + (0.15 if imp[name] >= 0 else -0.15), yy, label,
                va="center", ha="left" if imp[name] >= 0 else "right", fontsize=8, color="#52514e")
    ax.axvline(0, color="#52514e", linewidth=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order)
    ax.set_xlabel("Improvement in mean out-of-sample QLIKE over HAR-RV (%)")
    ax.set_title("Out-of-sample forecast accuracy relative to HAR-RV", loc="left")
    lo, hi = imp.min(), imp.max()
    ax.set_xlim(min(lo - 1.5, -1), hi + 1.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e3e3e3", linewidth=0.8)
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, hatch="///", edgecolor="white")]
    ax.legend(handles, ["Linear", "Tree-based", "Linear, post-hoc"], loc="upper left",
              bbox_to_anchor=(0, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_qlike_improvement.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved -> {TABLES / 'descriptive_stats.csv'} (+ .md)")
    print(f"Saved -> {FIG_DIR / 'fig1_log_rv.png'}")
    print(f"Saved -> {FIG_DIR / 'fig2_qlike_improvement.png'}")