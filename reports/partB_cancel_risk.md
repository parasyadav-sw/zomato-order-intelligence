# Part B Stage 2 — Cancellation-Risk Classifier

## 1. Framing and Imbalance Diagnostics

- **Positive class**: `cancelled = 1`.
- **Class distribution**:
  - Training (`9568` orders): `626` cancelled (6.5426%), `8942` completed (93.4574%).
  - Test (`2392` orders): `157` cancelled (6.5635%), `2235` completed (93.4365%).
- **Dummy baselines (test set)**:
  - "Never cancelled" dummy accuracy: **0.9344**
  - No-skill Precision-Recall AUC (equals positive rate): **0.0656**
- **Why accuracy and ROC-AUC mislead here**: Accuracy is dominated by the 93.5% negative majority class so predicting "never cancelled" achieves 93.44% accuracy while catching zero cancellations, and ROC-AUC credits true negatives through the false-positive rate ($\text{FP} / (\text{FP} + \text{TN})$) where a huge $\text{TN}$ denominator masks high false alarms. Precision-Recall AUC focuses directly on precision and recall for the rare cancelled class without dilution from abundant true negatives.

## 2. Leakage Audit with Evidence

- Training a plain logistic regression with `refund_issued` and `delivery_time_min` included produces a deceptively high test ROC-AUC of **0.9982** (reporting figure only).
- **Why excluded**: Both `refund_issued` (recorded only after cancellation/settlement) and `delivery_time_min` (observed only after delivery completes or fails) occur after the order-time decision boundary and do not exist when scoring cancellation risk at placement. They are removed from all subsequent models.
- **Stage 2 feature availability register**: `rider_load` is kept (live dispatch queue observable at placement), whereas `prep_time_min` is excluded (post-acceptance cooking duration, replaced by restaurant `avg_prep_min`).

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

## 3. Logistic Regression (Default vs Class-Weighted)

Hand-computed precision (`0.6250`), recall (`0.0955`), and F1 (`0.1657`) from the default confusion matrix match scikit-learn's `precision_score`, `recall_score`, and `f1_score` to within `1e-12`.

| Model (Test @ 0.5) | Precision | Recall | F1 | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| LogisticRegression (default) | 0.6250 | 0.0955 | 0.1657 | 2226 | 9 | 142 | 15 |
| LogisticRegression (class_weight=balanced) | 0.1719 | 0.7389 | 0.2788 | 1676 | 559 | 41 | 116 |

### Predicted Probabilities vs Class Predictions (5 High-Risk Test Orders, Default LR)

| order_id | actual_cancelled | predicted_prob | predicted_class_0.5 |
| --- | --- | --- | --- |
| 108498.0000 | 1.0000 | 0.8201 | 1.0000 |
| 107570.0000 | 1.0000 | 0.7641 | 1.0000 |
| 106784.0000 | 1.0000 | 0.7428 | 1.0000 |
| 108013.0000 | 1.0000 | 0.7309 | 1.0000 |
| 110762.0000 | 1.0000 | 0.6623 | 1.0000 |

## 4. Resampling and Imbalance Strategies (Stratified 5-Fold CV, Seed 42)

SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled.

| Approach | precision | recall | f1 | pr_auc_mean | pr_auc_std | roc_auc |
| --- | --- | --- | --- | --- | --- | --- |
| (a) LogisticRegression (default) | 0.5011 | 0.0607 | 0.1081 | 0.2815 | 0.0366 | 0.7908 |
| (c) LogisticRegression + SMOTE (in-fold) | 0.1559 | 0.6853 | 0.2539 | 0.2703 | 0.0337 | 0.7862 |
| (b) LogisticRegression (class_weight=balanced) | 0.1559 | 0.6933 | 0.2544 | 0.2686 | 0.0354 | 0.7879 |
| (e) XGBoost (scale_pos_weight) | 0.1713 | 0.6359 | 0.2698 | 0.2615 | 0.0268 | 0.7789 |
| (d) RandomForest (class_weight=balanced) | 0.2593 | 0.3388 | 0.2932 | 0.2484 | 0.0308 | 0.7715 |

- **Selection**: Ranked by mean cross-validated PR-AUC, the winner is **`(a) LogisticRegression (default)`** (mean PR-AUC = `0.2815`, fold std = `0.0366`).
- **Near-tie check**: The top two approaches (`(a) LogisticRegression (default)` at `0.2815` vs `(c) LogisticRegression + SMOTE (in-fold)` at `0.2703`) differ by `0.0112`, which is less than one fold standard deviation (`0.0366`), representing a statistical near-tie. Following the pre-registered criterion, `(a) LogisticRegression (default)` is carried forward.

## 5. Interpretable Decision Tree and Pruning

| Tree Variant | Train PR-AUC | Test PR-AUC | Train - Test Gap |
| --- | --- | --- | --- |
| Unpruned Decision Tree (`max_depth=None`) | 1.0000 | 0.0957 | 0.9043 |
| Pruned Decision Tree (`max_depth=4, min_samples_leaf=30`) | 0.2136 | 0.2102 | 0.0034 |

- Pruning dramatically reduces overfitting: the train-test PR-AUC gap drops from `0.9043` to `0.0034` while improving generalisation PR-AUC on test orders.
- **Root Gini impurity verification**: Hand formula $1 - (p_0^2 + p_1^2) = 0.122291610$ matches scikit-learn `tree_.impurity[0] = 0.122291610` (asserted `< 1e-9`).

### Pruned Tree Rules (`max_depth <= 4`)

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Business-Cost Threshold Tuning

Using business costs **INR 120** per false negative (missed cancellation -> wasted rider dispatch) and **INR 15** per false positive (false alarm -> proactive confirmation call), sweeping thresholds `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities selects **`0.12`** (OOF expected cost = **INR 5446.28 per 1,000 orders**), saved to `models/cancel_threshold.json`.

### Test-Set Evaluation (Chosen Model `(a) LogisticRegression (default)`, Test PR-AUC = `0.3420`)

| Threshold | Cost (INR / 1,000) | Recall | Precision | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.12 (cost-tuned OOF) | 5079.4314 | 0.5669 | 0.2507 | 1969 | 266 | 68 | 89 |
| 0.50 (default) | 7180.1839 | 0.0955 | 0.6250 | 2226 | 9 | 142 | 15 |

## 7. SHAP Explanation (XGBoost TreeExplainer)

### Global Top 5 Features (Mean Absolute SHAP Value)

| Feature | Mean |SHAP| |
| --- | --- |
| rider_load | 0.4630 |
| distance_km | 0.4354 |
| payment_mode_cod | 0.4104 |
| order_value_inr | 0.3803 |
| promo_used | 0.2291 |

### Individual Order Explanations (Raw Log-Odds Margin Additivity Asserted `< 1e-4`)

- **Highest Predicted Risk** (test idx `1870`, `order_id=103468`, predicted prob `0.9554`):
  - Base value (log-odds): `0.081436` | Sum of SHAP: `+2.983460` | Base + SHAP: `3.064896` vs raw margin `3.064895` (abs diff `5.06e-07`)
  - Top 3 contributions: `rider_load` (`+0.9144`), `weather_heavy_rain` (`+0.8423`), `order_value_inr` (`+0.5737`)
  - Ops explanation: Order 103468 (Bengaluru, `upi`, `heavy_rain`, distance=4.4, rider_load=6.0) carries elevated cancellation risk (95.5%) mainly due to `rider_load` (`+0.9144`), `weather_heavy_rain` (`+0.8423`), warranting a proactive confirmation call before rider dispatch.
- **Median Predicted Risk** (test idx `1663`, `order_id=106283`, predicted prob `0.2906`):
  - Base value (log-odds): `0.081436` | Sum of SHAP: `-0.974077` | Base + SHAP: `-0.892641` vs raw margin `-0.892641` (abs diff `5.33e-08`)
  - Top 3 contributions: `payment_mode_cod` (`+0.8871`), `order_value_inr` (`-0.8735`), `distance_km` (`-0.5354`)
  - Ops explanation: Order 106283 (Delhi, `cod`, `rain`, distance=1.48, rider_load=2.0) sits near typical baseline risk (29.1%), where opposing pushes from `payment_mode_cod` (`+0.8871`) and `order_value_inr` (`-0.8735`) largely balance out.
- **Lowest Predicted Risk** (test idx `1940`, `order_id=104885`, predicted prob `0.0173`):
  - Base value (log-odds): `0.081436` | Sum of SHAP: `-4.119382` | Base + SHAP: `-4.037946` vs raw margin `-4.037944` (abs diff `1.34e-06`)
  - Top 3 contributions: `rating` (`-0.8045`), `distance_km` (`-0.6856`), `promo_used` (`-0.5766`)
  - Ops explanation: Order 104885 (Bengaluru, `card`, `clear`, distance=1.79, rider_load=1.0) shows very low cancellation risk (1.7%) because protective factors led by `rating` (`-0.8045`) push its log-odds well below the base rate.

## 8. Saved Artefacts

- `models/cancel_pipeline.joblib` (0.003 MB, starts with `build_features` via `FunctionTransformer`)
- `models/cancel_threshold.json` (`threshold = 0.12`)
