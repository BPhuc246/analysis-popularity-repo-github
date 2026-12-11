# Báo cáo Modeling IE313

Dataset: 11926 repo; Train/Test=9540/2386; 5-fold; run=87a345cc8dca2093.

Best đã khóa trên CV: Stacking_Ensemble; Top 5: Stacking_Ensemble, LightGBM, CatBoost, XGBoost, ElasticNet.

Đạt toàn bộ ngưỡng CV/Holdout: False. R² Test=0.6301, MAE Test=0.1303, CV gap=0.0825.

Điểm CV sau tuning có thể lạc quan. Split đã từng được xem ở bản cũ; không phải test mới hoàn toàn. Kết quả là liên hệ cùng snapshot, không phải dự báo tương lai hay nhân quả.

## Phân tích theo mô hình

- Stacking_Ensemble: CV R²=0.6344; Test R²=0.6301; MAE=0.1303; gap=0.0825; Gap nhỏ; xem thêm hiệu suất và phần dư. Residual trung bình=-0.0067; lệch nhóm tối đa=0.0474. Kiểm tra thiên lệch theo nhóm.

- LightGBM: CV R²=0.6238; Test R²=0.6171; MAE=0.1329; gap=0.0493; Gap nhỏ; xem thêm hiệu suất và phần dư. Residual trung bình=-0.0071; lệch nhóm tối đa=0.0208. Thiên lệch nhóm nhỏ (không chứng minh độc lập).

- CatBoost: CV R²=0.6183; Test R²=0.6110; MAE=0.1341; gap=0.0444; Gap nhỏ; xem thêm hiệu suất và phần dư. Residual trung bình=-0.0067; lệch nhóm tối đa=0.0290. Thiên lệch nhóm nhỏ (không chứng minh độc lập).

- XGBoost: CV R²=0.6213; Test R²=0.6166; MAE=0.1337; gap=0.0655; Gap nhỏ; xem thêm hiệu suất và phần dư. Residual trung bình=-0.0067; lệch nhóm tối đa=0.0316. Thiên lệch nhóm nhỏ (không chứng minh độc lập).

- ElasticNet: CV R²=0.5615; Test R²=0.5433; MAE=0.1481; gap=0.0193; Dấu hiệu underfitting / thiếu thông tin. Residual trung bình=-0.0105; lệch nhóm tối đa=0.0651. Kiểm tra thiên lệch theo nhóm.

- SVR_RBF: CV R²=0.5815; Test R²=0.5853; MAE=0.1354; gap=0.1461; Dấu hiệu overfitting nhẹ. Residual trung bình=-0.0043; lệch nhóm tối đa=0.0567. Kiểm tra thiên lệch theo nhóm.

- Polynomial_Linear: CV R²=0.5395; Test R²=0.5356; MAE=0.1469; gap=0.0173; Dấu hiệu underfitting / thiếu thông tin. Residual trung bình=-0.0053; lệch nhóm tối đa=0.0334. Thiên lệch nhóm nhỏ (không chứng minh độc lập).

- Multiple_Linear: CV R²=0.5364; Test R²=0.5209; MAE=0.1514; gap=0.0120; Dấu hiệu underfitting / thiếu thông tin. Residual trung bình=-0.0102; lệch nhóm tối đa=0.0621. Kiểm tra thiên lệch theo nhóm.

- Polynomial_Ridge: CV R²=0.5204; Test R²=0.5128; MAE=0.1528; gap=0.0123; Dấu hiệu underfitting / thiếu thông tin. Residual trung bình=-0.0088; lệch nhóm tối đa=0.0661. Kiểm tra thiên lệch theo nhóm.

- Simple_Linear: CV R²=0.3883; Test R²=0.3806; MAE=0.1769; gap=0.0093; Dấu hiệu underfitting / thiếu thông tin. Residual trung bình=-0.0085; lệch nhóm tối đa=0.0534. Kiểm tra thiên lệch theo nhóm.

## Biểu đồ

![01_categorical](figures/01_categorical.png)

![01_correlation](figures/01_correlation.png)

![01_skew_example](figures/01_skew_example.png)

![01_target_distribution](figures/01_target_distribution.png)

![03_01_r2](figures/03_01_r2.png)

![03_02_mae](figures/03_02_mae.png)

![03_03_gap](figures/03_03_gap.png)

![03_04_cv_boxplot](figures/03_04_cv_boxplot.png)

![03_05_regression](figures/03_05_regression.png)

![03_06_actual_CatBoost](figures/03_06_actual_CatBoost.png)

![03_06_actual_ElasticNet](figures/03_06_actual_ElasticNet.png)

![03_06_actual_LightGBM](figures/03_06_actual_LightGBM.png)

![03_06_actual_Stacking_Ensemble](figures/03_06_actual_Stacking_Ensemble.png)

![03_06_actual_XGBoost](figures/03_06_actual_XGBoost.png)

![03_07_residual_CatBoost](figures/03_07_residual_CatBoost.png)

![03_07_residual_Dummy](figures/03_07_residual_Dummy.png)

![03_07_residual_ElasticNet](figures/03_07_residual_ElasticNet.png)

![03_07_residual_LightGBM](figures/03_07_residual_LightGBM.png)

![03_07_residual_Multiple_Linear](figures/03_07_residual_Multiple_Linear.png)

![03_07_residual_Polynomial_Linear](figures/03_07_residual_Polynomial_Linear.png)

![03_07_residual_Polynomial_Ridge](figures/03_07_residual_Polynomial_Ridge.png)

![03_07_residual_Simple_Linear](figures/03_07_residual_Simple_Linear.png)

![03_07_residual_Stacking_Ensemble](figures/03_07_residual_Stacking_Ensemble.png)

![03_07_residual_SVR_RBF](figures/03_07_residual_SVR_RBF.png)

![03_07_residual_XGBoost](figures/03_07_residual_XGBoost.png)

![03_08_distribution_CatBoost](figures/03_08_distribution_CatBoost.png)

![03_08_distribution_ElasticNet](figures/03_08_distribution_ElasticNet.png)

![03_08_distribution_LightGBM](figures/03_08_distribution_LightGBM.png)

![03_08_distribution_Stacking_Ensemble](figures/03_08_distribution_Stacking_Ensemble.png)

![03_08_distribution_XGBoost](figures/03_08_distribution_XGBoost.png)

![03_09_curve_Polynomial_Linear](figures/03_09_curve_Polynomial_Linear.png)

![03_09_curve_Polynomial_Ridge](figures/03_09_curve_Polynomial_Ridge.png)

![03_10_mae_decile](figures/03_10_mae_decile.png)

![03_11_importance](figures/03_11_importance.png)

![04_bootstrap](figures/04_bootstrap.png)