# Diebold-Mariano Tests (Task 4.4)

QLIKE loss differential, Newey-West HAC-adjusted standard errors.

| Baseline | Challenger | Mean QLIKE diff (baseline - challenger) | DM statistic | p-value | NW lags used | Significant at 5% | Better model (by sign) | Nested comparison (caveat applies) | Pre-specified |
|---|---|---|---|---|---|---|---|---|---|
| HAR-RV | HAR-X | 0.1238 | 4.2757 | <0.0001 | 7 | yes | HAR-X | yes | yes |
| HAR-X | LASSO | -0.0020 | -0.6938 | 0.4878 | 7 | no | HAR-X | no | yes |
| HAR-X | Random Forest | -0.1093 | -4.8922 | <0.0001 | 7 | yes | HAR-X | no | yes |
| HAR-X | XGBoost | -0.1084 | -4.5317 | <0.0001 | 7 | yes | HAR-X | no | yes |
| XGBoost (S&P only) | XGBoost | 0.0434 | 1.3901 | 0.1645 | 7 | no | XGBoost | yes | yes |
| HAR-RV | XGBoost (S&P only) | -0.0279 | -1.3305 | 0.1834 | 7 | no | HAR-RV | no | yes |
| HAR-RV | HAR-RV + VIX | 0.1338 | 4.7896 | <0.0001 | 7 | yes | HAR-RV + VIX | yes | no (post-hoc) |
| HAR-RV + VIX | HAR-X | -0.0100 | -3.0982 | 0.0019 | 7 | yes | HAR-RV + VIX | yes | no (post-hoc) |
| HAR-RV | HAR-X ex-VIX | 0.0087 | 1.1913 | 0.2335 | 7 | no | HAR-X ex-VIX | yes | no (post-hoc) |
| HAR-X ex-VIX | HAR-X | 0.1151 | 4.4050 | <0.0001 | 7 | yes | HAR-X | yes | no (post-hoc) |

**Caveat (nested rows):** in each row marked nested, the smaller model uses a subset of the larger model's inputs. Under nesting the DM statistic does not follow the standard normal distribution (Clark and McCracken 2001; Clark and West 2007, whose results are for linear models and squared-error loss), and the usual test is typically conservative: it can miss a real gain from the extra inputs. Treat those p-values as indicative, not definitive, and say so explicitly in Chapter 5.

**Post-hoc rows:** the two HAR-RV + VIX comparisons were added after the six pre-specified comparisons had been run and the SHAP results seen; the two HAR-X ex-VIX comparisons were added on 2026-10-08 at the reviewer's request. They describe where HAR-X's gain comes from; they are not part of the pre-specified test set, so read their p-values more cautiously (Bonferroni for all 10 tests: 0.05/10 = 0.005).