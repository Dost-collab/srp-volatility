# Diebold-Mariano Tests (Task 4.4)

QLIKE loss differential, Newey-West HAC-adjusted standard errors.

| Baseline | Challenger | Mean QLIKE diff (baseline - challenger) | DM statistic | p-value | NW lags used | Significant at 5% | Better model (by sign) | Nested comparison (caveat applies) |
|---|---|---|---|---|---|---|---|---|
| HAR-RV | HAR-X | 0.1238 | 4.2757 | <0.0001 | 7 | yes | HAR-X | yes |
| HAR-X | LASSO | -0.0020 | -0.6938 | 0.4878 | 7 | no | HAR-X | no |
| HAR-X | Random Forest | -0.1093 | -4.8922 | <0.0001 | 7 | yes | HAR-X | no |
| HAR-X | XGBoost | -0.1084 | -4.5317 | <0.0001 | 7 | yes | HAR-X | no |
| XGBoost (S&P only) | XGBoost | 0.0434 | 1.3901 | 0.1645 | 7 | no | XGBoost | yes |
| HAR-RV | XGBoost (S&P only) | -0.0279 | -1.3305 | 0.1834 | 7 | no | HAR-RV | no |

**Caveat (nested rows):** in HAR-RV vs HAR-X and in XGBoost (S&P only) vs XGBoost, the smaller model uses a subset of the larger model's inputs. Under nesting the DM statistic does not follow the standard normal distribution (Clark and McCracken 2001; Clark and West 2007, whose results are for linear models and squared-error loss), and the usual test is typically conservative: it can miss a real gain from the extra inputs. Treat those p-values as indicative, not definitive, and say so explicitly in Chapter 5.