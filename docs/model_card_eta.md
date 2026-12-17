# Model Card — Delivery-Time (ETA) Regression Pipeline

## Model Details
- **Model Name / Version**: `eta-lasso-v1.0.0` (`Lasso(alpha=0.01)` inside a scikit-learn `Pipeline` starting with `FunctionTransformer(build_features)`).
- **Artefact Path**: `models/eta_pipeline.joblib` (`0.003 MB`, SHA-256 `ac97629e566f882c0ef46ad92f04fc02c27da27b055a279b628d216f8e76d3cc`).
- **Task**: Point regression predicting `delivery_time_min` (minutes) at order checkout.

## Intended Use
- **Primary use**: Display expected delivery duration to customers at checkout and feed downstream dispatch SLA monitoring via `POST /predict/eta`.
- **Out-of-scope**: Not intended for post-hoc courier payroll disputes or extreme non-standard catering orders outside the training distribution.

## Training Data
- **Source**: `data/train.csv` (`9,568` orders, 80% stratified split of `11,960` cleaned orders from `data/orders.csv`, Jan–Apr 2026) joined with `data/restaurants.csv`.
- **Features**: 10 raw order inputs (`restaurant_id`, `order_ts`, `city`, `items`, `order_value_inr`, `distance_km`, `rider_load`, `weather`, `payment_mode`, `promo_used`) transformed by `src/features.py:build_features` (with training-only `restaurant_freq`, cyclical hour, `dist_x_rain`, `value_per_item`, `dist_band`, and `restaurants.csv` metadata). `prep_time_min` is excluded as post-acceptance leakage.

## Evaluation Metrics (`data/test.csv`, `2,392` Orders)
- **Overall**: Test RMSE = **5.5823 min** (62.15% reduction vs constant-mean baseline `14.7496` min), Test MAE = **4.1515 min**, Test $R^2$ = **0.8567**.
- **By City**: Bengaluru (`5.2833` min RMSE), Delhi (`5.4775`), Hyderabad (`5.4395`), Mumbai (`5.4268`), Pune (`6.2563`).
- **By Distance Band**: Short `<= 3 km` (`4.3510` min RMSE, residual std `4.3517`), Medium `3-7 km` (`4.9636`, std `4.9567`), Long `> 7 km` (`6.3145`, std `6.3187`), Distance Missing (`14.1583` min RMSE, 91 orders).

## Limitations and Ethical Considerations
- **Heteroscedastic spread**: Residual standard deviation widens with distance (`4.3517` -> `6.3187` min), so customer-facing UIs should show a distance-scaled ETA window rather than an exact single minute.
- **Missing GPS distance**: When `distance_km` is missing, median imputation pushes RMSE to `14.1583` min; real-time serving rejects missing `distance_km` via Pydantic validation (`422`).
- **Security**: `models/eta_pipeline.joblib` must never be loaded from an untrusted source.
