# Diebold-Mariano Tests (Task 4.4)

QLIKE loss differential, Newey-West HAC-adjusted standard errors.

| Baseline | Challenger | Mean QLIKE diff (baseline - challenger) | DM statistic | p-value | NW lags used | Significant at 5% | Better model (by sign) | Nested comparison (caveat applies) |
|---|---|---|---|---|---|---|---|---|
| HAR-RV | HAR-X | 0.0359 | 1.5611 | 0.1185 | 7 | no | HAR-X | yes |
| HAR-X | LASSO | -0.0079 | -0.3239 | 0.7460 | 7 | no | HAR-X | no |
| HAR-X | Random Forest | 0.1153 | 1.1221 | 0.2618 | 7 | no | Random Forest | no |
| HAR-X | XGBoost | -0.0321 | -0.2002 | 0.8413 | 7 | no | HAR-X | no |

**Caveat:** the HAR-RV vs HAR-X comparison is a nested-model comparison (HAR-RV is HAR-X with the intermarket coefficients set to zero). Clark and West (2007) show the standard DM test can over-reject in this case. Treat that row's p-value as indicative, not definitive, and say so explicitly in Chapter 5.