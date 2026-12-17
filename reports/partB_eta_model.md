# Part B Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

- **Business objective**: Show customers a trustworthy estimated delivery time (`delivery_time_min`) at checkout.
- **ML framing**: Supervised tabular regression predicting `delivery_time_min` (minutes), evaluated primarily on **RMSE** (minutes, penalising large misses).
- **Training-mean baseline**: Predicting the training-set mean (`53.92` minutes) for every order yields a test-set reporting baseline RMSE of **14.7496 minutes**.
- **Success criterion**: At least a **30% relative reduction** in test RMSE (`<= 10.3247` minutes). Our final `Lasso` model achieves **5.5823 minutes** (**62.15% reduction**, MAE `4.1515` min, $R^2 = 0.8567$), exceeding the target.

## 2. Feature Engineering, Rank Check, and Leakage Register

- `src/features.py:build_features(df, freq_counts)` joins `data/restaurants.csv` (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), extracts `hour` and `is_peak` ($19 \le \text{hour} \le 21$), encodes cyclical time (`hour_sin`, `hour_cos`), maps `restaurant_id` to training-only order counts (`restaurant_freq`, defaulting to 0 for unseen IDs; uses no target values so computing once on training data is leak-free), and creates interaction (`dist_x_rain`) and ratio (`value_per_item`) features plus `dist_band` (`short`, `medium`, `long`).
- Wrapped via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as the first step of every saved scikit-learn pipeline so training and serving execute identical code.
- **Linear-family design matrix rank check**: With `OneHotEncoder(drop="first", handle_unknown="ignore")` and an explicit intercept column, `np.linalg.matrix_rank([1, X])` = **32** and `X.shape[1] + 1` = **32** (full column rank confirmed).

### Leakage Register

| column | status | reason |
| --- | --- | --- |
| order_id | Excluded | Surrogate primary key assigned sequentially; carries no causal signal. |
| customer_id | Excluded | High-cardinality identifier; excluded to avoid ID memorisation and cold-start failure. |
| order_ts | Excluded (transformed) | Raw timestamp replaced by order-time calendar features: hour, is_peak, hour_sin, hour_cos. |
| restaurant_id | Excluded (transformed) | Raw ID replaced by training-only frequency encoding (restaurant_freq) and restaurants.csv attributes. |
| prep_time_min | Excluded | Actual kitchen preparation duration is observed only after cooking finishes, not at order placement; replaced by restaurant avg_prep_min. |
| rider_load | Kept | Live zone dispatch queue count is observable by the platform at checkout / ETA quote time. |
| delivery_time_min | Target (Stage 1) / Excluded (Stage 2) | Target variable for ETA regression; post-delivery outcome unavailable at order time for cancellation risk. |
| cancelled | Excluded (Stage 1) / Target (Stage 2) | Post-order outcome unknown when quoting ETA; target variable for Stage 2 cancellation classifier. |
| refund_issued | Excluded | Post-outcome target leakage recorded only after cancellation or refund settlement. |
| is_value_outlier | Excluded | Audit flag derived from order_value_inr fences in Part A; excluded to prevent redundant flag dependence. |

## 3. Linear Regression and KNN Results

Baseline (dropped) categories for `drop="first"` one-hot encoding: `city` = `Bengaluru`, `weather` = `clear`, `payment_mode` = `card`, `cuisine` = `Biryani`, `dist_band` = `long`.

### Linear Regression Top 3 Coefficients (by Absolute Magnitude)

| feature | coef | abs_coef |
| --- | --- | --- |
| weather_heavy_rain | 14.0401 | 14.0401 |
| distance_km | 10.9951 | 10.9951 |
| weather_rain | 5.9619 | 5.9619 |

- Interpretation (numeric features are standardised to unit variance; dummies are relative to their baseline category):
  1. `weather_heavy_rain` (+14.0401): difference in minutes relative to baseline weather `clear`.
  2. `distance_km` (+10.9951): change in minutes per 1 standard deviation increase.
  3. `weather_rain` (+5.9619): difference in minutes relative to baseline weather `clear`.

### KNN 5-Fold Cross-Validation RMSE (Odd $k = 3 \dots 31$)

| k | cv_rmse_mean | cv_rmse_std |
| --- | --- | --- |
| 3.0000 | 8.1880 | 0.2230 |
| 5.0000 | 7.7672 | 0.2266 |
| 7.0000 | 7.5910 | 0.2387 |
| 9.0000 | 7.5245 | 0.2557 |
| 11.0000 | 7.4949 | 0.2836 |
| 13.0000 | 7.4886 | 0.2783 |
| 15.0000 | 7.4936 | 0.2695 |
| 17.0000 | 7.4832 | 0.2640 |
| 19.0000 | 7.4998 | 0.2729 |
| 21.0000 | 7.5143 | 0.2830 |
| 23.0000 | 7.5387 | 0.2822 |
| 25.0000 | 7.5528 | 0.2813 |
| 27.0000 | 7.5667 | 0.2849 |
| 29.0000 | 7.5845 | 0.2852 |
| 31.0000 | 7.6031 | 0.2808 |

Best KNN: **$k = 17$** (CV RMSE = `7.4832` min).

## 4. Regularisation (Ridge, Lasso, ElasticNet)

Evaluated over a 13-point logarithmic grid ($10^{-3}$ to $10^3$) via 5-fold CV (seed 42):

| Model | Best Alpha | CV RMSE Mean | CV RMSE Std | Val RMSE |
| --- | --- | --- | --- | --- |
| Ridge | 1.0000 | 5.4178 | 0.1885 | 5.4222 |
| Lasso | 0.0100 | 5.4143 | 0.1889 | 5.4112 |
| ElasticNet | 0.0010 | 5.4174 | 0.1887 | 5.4197 |

<details>
<summary>Full 13-point regularisation grid results</summary>

| model | alpha | cv_rmse_mean | cv_rmse_std |
| --- | --- | --- | --- |
| Ridge | 0.0010 | 5.4178 | 0.1885 |
| Ridge | 0.0032 | 5.4178 | 0.1885 |
| Ridge | 0.0100 | 5.4178 | 0.1885 |
| Ridge | 0.0316 | 5.4178 | 0.1885 |
| Ridge | 0.1000 | 5.4178 | 0.1885 |
| Ridge | 0.3162 | 5.4178 | 0.1885 |
| Ridge | 1.0000 | 5.4178 | 0.1885 |
| Ridge | 3.1623 | 5.4178 | 0.1886 |
| Ridge | 10.0000 | 5.4185 | 0.1887 |
| Ridge | 31.6228 | 5.4267 | 0.1895 |
| Ridge | 100.0000 | 5.4791 | 0.1925 |
| Ridge | 316.2278 | 5.6561 | 0.1986 |
| Ridge | 1000.0000 | 6.0092 | 0.2063 |
| Lasso | 0.0010 | 5.4170 | 0.1887 |
| Lasso | 0.0032 | 5.4158 | 0.1886 |
| Lasso | 0.0100 | 5.4143 | 0.1889 |
| Lasso | 0.0316 | 5.4166 | 0.1893 |
| Lasso | 0.1000 | 5.4606 | 0.1908 |
| Lasso | 0.3162 | 5.7786 | 0.1947 |
| Lasso | 1.0000 | 6.4877 | 0.1854 |
| Lasso | 3.1623 | 8.6740 | 0.2044 |
| Lasso | 10.0000 | 13.5031 | 0.3500 |
| Lasso | 31.6228 | 14.5551 | 0.3256 |
| Lasso | 100.0000 | 14.5551 | 0.3256 |
| Lasso | 316.2278 | 14.5551 | 0.3256 |
| Lasso | 1000.0000 | 14.5551 | 0.3256 |
| ElasticNet | 0.0010 | 5.4174 | 0.1887 |
| ElasticNet | 0.0032 | 5.4182 | 0.1890 |
| ElasticNet | 0.0100 | 5.4306 | 0.1904 |
| ElasticNet | 0.0316 | 5.5072 | 0.1952 |
| ElasticNet | 0.1000 | 5.7430 | 0.2010 |
| ElasticNet | 0.3162 | 6.2170 | 0.2068 |
| ElasticNet | 1.0000 | 7.5851 | 0.2301 |
| ElasticNet | 3.1623 | 10.6362 | 0.2677 |
| ElasticNet | 10.0000 | 13.6479 | 0.3097 |
| ElasticNet | 31.6228 | 14.5551 | 0.3256 |
| ElasticNet | 100.0000 | 14.5551 | 0.3256 |
| ElasticNet | 316.2278 | 14.5551 | 0.3256 |
| ElasticNet | 1000.0000 | 14.5551 | 0.3256 |

</details>

- **Lasso sparsity**: At $\alpha = 0.01$, Lasso sets **10** coefficients to exactly zero: `['rating', 'hour', 'hour_sin', 'restaurant_freq', 'city_Delhi', 'city_Mumbai', 'city_Pune', 'payment_mode_cod', 'payment_mode_wallet', 'cuisine_Pizza']`.
- **Why Lasso zeroes weights while Ridge does not**: Lasso's $L_1$ constraint region has sharp corners along coordinate axes where the loss contours frequently touch first, driving weak or redundant coefficients (such as a dummy indistinguishable from its baseline category) to exact zero, whereas Ridge's spherical $L_2$ constraint shrinks coefficients smoothly toward zero without corners.

## 5. Tree Ensembles (Canonical 80/20 ETA Validation Split)

- **Random Forest (`n_estimators=200, min_samples_leaf=5, oob_score=True`)** on 80% ETA train (`7654` rows):
  - Out-of-bag $R^2$: **0.8368**
  - 20% ETA validation split $R^2$: **0.8352** (RMSE `5.8088` min)
  - Test $R^2$ (reporting figure only): **0.8320**
- **XGBoost with early stopping (`early_stopping_rounds=30`, never inside CV)**:
  - Best iteration: **149** (validation RMSE `5.4901` min).

### Random Forest Top 5 Features: Impurity vs Permutation Importance

| feature | impurity_importance |
| --- | --- |
| distance_km | 0.6672 |
| avg_prep_min | 0.1279 |
| dist_x_rain | 0.0568 |
| rider_load | 0.0297 |
| is_peak | 0.0236 |

| feature | permutation_importance |
| --- | --- |
| distance_km | 1.0337 |
| avg_prep_min | 0.2036 |
| dist_x_rain | 0.0884 |
| rider_load | 0.0431 |
| is_peak | 0.0428 |

Impurity-based importance and permutation importance can disagree because impurity importance reflects how often a feature reduces training variance (favoring continuous, high-variance features), whereas permutation importance measures the actual out-of-sample drop on the validation set and splits credit across correlated predictors.

## 6. Tuning Protocol and Experiment Tracking

- Exhaustive `GridSearchCV` (6 combinations) tuned `RandomForestRegressor` (`max_depth`, `min_samples_leaf`), while `RandomizedSearchCV` (20 sampled configurations, seed 42) tuned `XGBRegressor` without `early_stopping_rounds`.
- All runs are logged in `experiments/experiment_log.csv` (`16` rows, `data_version = 074f6298b4c02ca670deee802549323b2545f3211f28fb55f6262017b5ce29de`). Only the single `FINAL` row holds test metrics.

## 7. Residual and Segment Analysis on Test Set

- **Overall test residuals (`actual - predicted`)**: mean = `0.0078` min, std = `5.5835` min.
- **Business translation**: A typical ETA estimate is off by about **4.2 minutes** (MAE) with RMSE **5.58 minutes** (~62.2% better than the constant-mean baseline).

### Test RMSE by City

| City | Orders | RMSE (min) | Residual Mean | Residual Std |
| --- | --- | --- | --- | --- |
| Bengaluru | 518 | 5.2833 | 0.0053 | 5.2884 |
| Delhi | 450 | 5.4775 | 0.1729 | 5.4809 |
| Hyderabad | 426 | 5.4395 | -0.0654 | 5.4455 |
| Mumbai | 525 | 5.4268 | 0.1957 | 5.4285 |
| Pune | 473 | 6.2563 | -0.2892 | 6.2562 |

### Test RMSE by Distance Band (and Missing Distance)

| Distance Band | Orders | RMSE (min) | Residual Mean | Residual Std |
| --- | --- | --- | --- | --- |
| short (<= 3.0 km) | 950 | 4.3510 | 0.1172 | 4.3517 |
| medium (3.0 - 7.0 km] | 1021 | 4.9636 | -0.3044 | 4.9567 |
| long (> 7.0 km) | 330 | 6.3145 | 0.2614 | 6.3187 |
| distance missing | 91 | 14.1583 | 1.4491 | 14.1620 |

- **Heteroscedasticity with distance**: Error spread (residual standard deviation) **grows** from `4.35` min on short orders to `6.32` min on long orders (`> 7.0 km`), so the customer UI should show a widening ETA range (for example $\pm 1$ band width scaled by distance) rather than a falsely precise point minute.
- **Limitations**: First, `prep_time_min` is excluded at order time because actual kitchen cooking variability only materialises post-acceptance, leaving an irreducible ~2.7-minute floor from restaurant prep noise. Second, the model is least reliable on the **`distance missing`** segment (RMSE `14.16` min) and long-distance orders (`> 7.0 km`, RMSE `6.31` min), where missing GPS distance forces median imputation.

## 8. Saved Model Artefact

- **Path**: `models/eta_pipeline.joblib`
- **Size**: `0.003 MB` (under 25 MB limit)
- **SHA-256**: `ac97629e566f882c0ef46ad92f04fc02c27da27b055a279b628d216f8e76d3cc`
- **Security notice**: A `joblib` / pickle model file can execute arbitrary code upon deserialisation and **must never be loaded from an untrusted source**.
