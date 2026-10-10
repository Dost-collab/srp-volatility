# Final Results - 5 Models + 3 Ablation/Decomposition Models (Task 4.3)

Out-of-sample only: 2182 days, 2018-01-02 to 2026-09-10. Log features; VIX as implied variance. The post-hoc rows were added after seeing the pre-specified results.

| Model | OOS QLIKE (median) | OOS QLIKE (mean) | OOS MSE (median) | OOS MSE (mean) | Raw log-RV R2 | % of noise ceiling | Smearing factor (median) | % QLIKE improvement vs HAR-RV (median) | % QLIKE improvement vs HAR-RV (mean) |
|---|---|---|---|---|---|---|---|---|---|
| HAR-RV | 0.7713 | 1.5691 | 4.412e-09 | 2.924e-07 | 0.1018 | 58.6007 | 4.7041 | 0.0000 | 0.0000 |
| HAR-X | 0.7042 | 1.4453 | 2.782e-09 | 5.638e-07 | 0.1558 | 89.6934 | 4.2478 | 8.7068 | 7.8928 |
| LASSO | 0.7136 | 1.4473 | 2.825e-09 | 4.477e-07 | 0.1552 | 89.3764 | 4.2427 | 7.4825 | 7.7666 |
| Random Forest | 0.7740 | 1.5546 | 3.892e-09 | 2.661e-07 | 0.1289 | 74.2206 | 4.9532 | -0.3441 | 0.9252 |
| XGBoost | 0.7689 | 1.5536 | 4.078e-09 | 3.213e-07 | 0.1224 | 70.4399 | 4.7028 | 0.3149 | 0.9870 |
| XGBoost (S&P only) | 0.8104 | 1.5970 | 3.866e-09 | 3.255e-07 | 0.0933 | 53.7016 | 4.9919 | -5.0696 | -1.7758 |
| HAR-RV + VIX (post-hoc) | 0.6908 | 1.4353 | 2.774e-09 | 4.432e-07 | 0.1591 | 91.5865 | 4.1772 | 10.4327 | 8.5271 |
| HAR-X ex-VIX (post-hoc) | 0.7702 | 1.5604 | 4.276e-09 | 2.966e-07 | 0.0998 | 57.4695 | 4.7832 | 0.1424 | 0.5576 |