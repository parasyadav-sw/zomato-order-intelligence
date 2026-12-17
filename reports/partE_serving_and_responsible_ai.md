# Part E — Serving, MLOps, Monitoring, and Responsible AI

## 1. API Serving and Training-Serving Parity (`app/main.py`, `tests/api_checks.py`)

- FastAPI loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json` once on startup inside `lifespan`.
- Both pipelines embed `src/features.py:build_features(df, freq_counts)` via `FunctionTransformer`, so training-set `restaurant_id` frequency counts travel inside the saved artefacts and offline vs API predictions agree to within `< 1e-9` across 5 complete `data/test.csv` rows (`tests/api_checks.py` exits `0`).
- Invalid inputs (e.g., `items = 0`) return HTTP `422`, and prompt-injection attempts to `POST /support/ask` return `refused = true`.

## 2. Release Gates (`mlops/pipeline_gates.py`)

- Three automated gates verify data quality (`data/train.csv`), model quality (`ETA RMSE <= 0.70 * baseline`, `Cancel PR-AUC >= 2 * positive_rate`, no NaN probabilities), and output sanity (`ETA > 0`, binary `(0, 1)` cancel flags).
- **Configurable minority-share threshold**: The 5% minority-class share threshold is configurable and relaxed for naturally rare events because real cancellation rates sit around ~6.5% and can dip slightly below 5% in off-peak cohorts without representing a pipeline failure.

## 3. Structured Logging and Monitoring (`mlops/monitoring.py`)

Simulated 200 requests via `TestClient` (90 `/predict/eta`, 100 `/predict/cancel-risk`, 10 `/support/ask`) logging to `logs/predictions.jsonl` without raw payloads or PII:

- **Counter**: `total_predictions = 200`, `total_errors = 0`
- **Gauge**: `cancel_flag_rate_last_100 = 0.1400` (over last 100 cancel-risk requests)
- **Latency Distribution**: **P50 = `15.22` ms**, **P95 = `26.47` ms**, **P99 = `158.46` ms** (mean `62.68` ms)
- **Why P99 matters more than average**: At thousands of orders per hour, a low average latency can hide severe tail spikes where the slowest 1% of requests breach checkout/dispatch timeouts and degrade customer experience.

## 4. Drift Detection (`mlops/drift.py`)

Reference: `data/train.csv` (`9568` rows; `prep_time_min` monitored as a raw input and explicitly marked `not a model feature`).

### Comparison (a): `data/train.csv` vs Unshifted `data/test.csv` (`2392` rows)

| Feature | Model Role | Bins | KS Stat | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | N/A | N/A | 0.0007 | no drift |

### Comparison (b): `data/train.csv` vs Shifted `data/test.csv` (`distance_km + 4`, `heavy_rain = 25%` = `598` / `2392` rows)

| Feature | Model Role | Bins | KS Stat | KS p-value | PSI | Status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 | N/A | N/A | 0.2326 | significant drift |

- **Retraining rule**: Trigger an automated shadow retrain whenever any active model feature records PSI > `0.20` (`significant drift`) for two consecutive daily windows or when two features sit in the `0.10-0.20` (`monitor`) band alongside a drop in rolling accuracy/cost metrics. Promote the newly trained candidate only if it passes all `mlops/pipeline_gates.py` checks and beats the incumbent on held-out cost or RMSE.

## 5. Fairness Audit (`data/test.csv`, Threshold = `0.12`)

| City | Orders | Positives | Selection Rate | TPR | FPR | Precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1544 | 0.4848 | 0.1320 | 0.2000 |
| Delhi | 450 | 25 | 0.1200 | 0.4800 | 0.0988 | 0.2222 |
| Hyderabad | 426 | 29 | 0.1455 | 0.6897 | 0.1058 | 0.3226 |
| Mumbai | 525 | 29 | 0.1848 | 0.6552 | 0.1573 | 0.1959 |
| Pune | 473 | 41 | 0.1311 | 0.5366 | 0.0926 | 0.3548 |

- **Demographic Parity Difference** (`max - min` selection rate): **`0.0648`**
- **Equal Opportunity Difference** (`max - min` TPR): **`0.2097`**
- **Selection Ratio** (`min / max` selection rate): **`0.6495`** — **FLAGGED (< 0.80)**
- **Honest interpretation**: Each city holds only `25` to `41` actual cancellations in the test set, so a swing of 2-3 false negatives noticeably moves city TPR (`EO_diff = 0.2097`). Selection rates range from `0.1200` to `0.1848`, yielding a selection ratio of `0.6495` which falls below the `0.80` four-fifths benchmark and is therefore flagged. Because city is included as a one-hot feature and weather/payment distributions vary slightly across samples, small-sample variance amplifies the min/max ratio.
- **Mitigation and trade-off**: If city disparities widened in production, we could apply city-calibrated decision thresholds (post-processing equal-opportunity calibration); the trade-off is that lowering the threshold in one city increases proactive confirmation calls (INR 15 FP cost) while raising it in another risks extra wasted dispatches (INR 120 FN cost).

## 6. Privacy Classification and Logging Governance

| File | Column / Key | Classification | Rationale |
| --- | --- | --- | --- |
| restaurants.csv | restaurant_id | Direct identifier | Unique partner key; drop from public logs. |
| restaurants.csv | cuisine | Non-identifying | Aggregate menu category. |
| restaurants.csv | rating | Non-identifying | Rounded public restaurant score. |
| restaurants.csv | avg_prep_min | Non-identifying | Restaurant-level operational average. |
| restaurants.csv | price_tier | Non-identifying | Coarse 1-3 price bracket. |
| customers.csv | customer_id | Direct identifier | Unique customer key; never log or expose. |
| customers.csv | city | Quasi-identifier | Coarse location; combines with habits to narrow identity. |
| customers.csv | monthly_orders | Quasi-identifier | Behavioural frequency pattern. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Spending profile. |
| customers.csv | promo_share | Quasi-identifier | Discount-usage signature. |
| customers.csv | late_night_share | Quasi-identifier | Temporal habit signature. |
| orders.csv | order_id | Direct identifier | Unique transaction primary key. |
| orders.csv | customer_id | Direct identifier | Foreign key identifying customer. |
| orders.csv | restaurant_id | Direct identifier | Foreign key identifying partner restaurant. |
| orders.csv | order_ts | Quasi-identifier | Exact minute timestamp links transactions when combined with city/amount. |
| orders.csv | city | Quasi-identifier | Geographic stratum. |
| orders.csv | items | Non-identifying | Small integer basket count. |
| orders.csv | order_value_inr | Quasi-identifier | Exact rupee amount can single out rare orders. |
| orders.csv | distance_km | Quasi-identifier | Route distance approximates customer-restaurant radius. |
| orders.csv | prep_time_min | Non-identifying | Kitchen preparation duration. |
| orders.csv | rider_load | Non-identifying | Fleet queue count. |
| orders.csv | weather | Non-identifying | Regional weather band. |
| orders.csv | payment_mode | Quasi-identifier | Payment preference. |
| orders.csv | promo_used | Non-identifying | Binary promo indicator. |
| orders.csv | delivery_time_min | Non-identifying | Observed delivery duration. |
| orders.csv | cancelled | Non-identifying | Binary order outcome. |
| orders.csv | refund_issued | Non-identifying | Binary post-order refund flag. |
| anomaly_truth.csv | order_id | Direct identifier | Transaction key identifying flagged orders. |
| interactions.csv | user_id | Direct identifier | Separate rating-panel user identifier. |
| interactions.csv | restaurant_id | Direct identifier | Partner restaurant identifier. |
| interactions.csv | rating | Non-identifying | 1-5 integer rating. |
| tickets.csv | ticket_id | Direct identifier | Support ticket key. |
| tickets.csv | text | Quasi-identifier | Free-text complaint may contain user phrasing or PII in production. |
| tickets.csv | category | Non-identifying | 6-class triage label. |
| help_center.json | doc_id | Non-identifying | Public policy document identifier. |
| help_center.json | text | Non-identifying | Public platform policy text. |
| golden_set.json | question | Non-identifying | Synthetic benchmark policy question. |
| golden_set.json | expected_doc_id | Non-identifying | Target policy document identifier. |

- **Logging decision**: Prediction logs (`logs/predictions.jsonl`) store **no user or order identifiers at all** (neither raw nor pseudonymised), recording only UTC timestamp, model version, endpoint, prediction, confidence, and latency; monitoring SLAs and aggregate drift checks do not need record-level IDs, so omitting them eliminates linkage risk entirely.
- **Pseudonymisation vs anonymisation**: *Pseudonymisation* replaces direct identifiers with a reversible or keyed token (such as a salted hash) so records can still be linked or re-identified with the key, whereas *anonymisation* irreversibly strips or generalises identifying attributes so an individual can no longer be identified by any reasonable means.

## 7. Human Oversight Policy Table

| Risk Band | Action | Test Orders | Expected / 1,000 Orders | Cost Implication |
| --- | --- | --- | --- | --- |
| Low (p < 0.12) | No intervention (standard dispatch) | 2037 | 851.6000 | INR 0 intervention cost; residual missed-cancel risk INR 120/FN |
| Medium (0.12 <= p < 0.35) | Automated in-app / SMS confirmation prompt | 289 | 120.8000 | Near-zero messaging cost; filters accidental COD/rain orders early |
| High (p >= 0.35) | Human support confirmation call before dispatch | 66 | 27.6000 | INR 15/call (~INR 414/1,000); saves INR 120 wasted dispatch |
