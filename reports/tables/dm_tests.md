# Diebold-Mariano Tests (Task 4.4)

QLIKE loss differential, Newey-West HAC-adjusted standard errors.

| Baseline | Challenger | Mean QLIKE diff (baseline - challenger) | DM statistic | p-value | NW lags used | Significant at 5% | Better model (by sign) | Nested comparison (caveat applies) |
|---|---|---|---|---|---|---|---|---|
| HAR-RV | HAR-X | -0.0970 | -1.3461 | 0.1783 | 7 | no | HAR-RV | yes |
| HAR-X | LASSO | 0.0789 | 1.0964 | 0.2729 | 7 | no | LASSO | no |
| HAR-X | Random Forest | 0.1790 | 2.3815 | 0.0172 | 7 | yes | Random Forest | no |
| HAR-X | XGBoost | 0.1604 | 2.1088 | 0.0350 | 7 | yes | XGBoost | no |

**Caveat:** the HAR-RV vs HAR-X comparison is a nested-model comparison (HAR-RV is HAR-X with the intermarket coefficients set to zero). Clark and West (2007) show the standard DM test can over-reject in this case. Treat that row's p-value as indicative, not definitive, and say so explicitly in Chapter 5.