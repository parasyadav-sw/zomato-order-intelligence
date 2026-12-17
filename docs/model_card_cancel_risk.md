# Model Card — Cancellation-Risk Classifier

## Model Details
- **Model Name / Version**: `cancel-logreg-v1.0.0` (`LogisticRegression(max_iter=1000)` inside a scikit-learn `Pipeline` starting with `FunctionTransformer(build_features)`).
- **Artefact Paths**: `models/cancel_pipeline.joblib` (`0.003 MB`), `models/cancel_threshold.json` (`threshold = 0.12`).
- **Task**: Binary classification predicting order-time cancellation probability (`cancelled = 1`).

## Intended Use
- **Primary use**: Flag high-risk orders at placement (`POST /predict/cancel-risk`) for proactive confirmation messaging or human support calls before dispatching a rider.
- **Out-of-scope**: Not intended for punitive customer account blocking, credit scoring, or automated cancellation without customer confirmation.

## Training Data
- **Source**: `data/train.csv` (`9,568` orders: `626` cancelled / `6.54%`, `8,942` completed / `93.46%`).
- **Leakage Controls**: Excludes `refund_issued`, `delivery_time_min`, and `prep_time_min`; retains `rider_load` as observable live dispatch queue telemetry.

## Evaluation Metrics (`data/test.csv`, `2,392` Orders, `157` Positives)
- **Overall**: Test PR-AUC = **0.3420** (vs no-skill `0.0656`).
- **At Cost-Tuned Threshold `0.12`** (INR 120 FN / INR 15 FP): Expected cost = **INR 5,079.43 / 1,000 orders** (vs INR 7,180.18 at `0.50`), Recall = **0.5669**, Precision = **0.2507** (`TP=89, FP=266, FN=68, TN=1969`).
- **By City (`threshold = 0.12`)**:
  - Bengaluru (`518` orders, `33` pos): Selection `0.1544`, TPR `0.4848`, FPR `0.1320`, Precision `0.2000`
  - Delhi (`450` orders, `25` pos): Selection `0.1200`, TPR `0.4800`, FPR `0.0988`, Precision `0.2222`
  - Hyderabad (`426` orders, `29` pos): Selection `0.1455`, TPR `0.6897`, FPR `0.1058`, Precision `0.3226`
  - Mumbai (`525` orders, `29` pos): Selection `0.1848`, TPR `0.6552`, FPR `0.1573`, Precision `0.1959`
  - Pune (`473` orders, `41` pos): Selection `0.1311`, TPR `0.5366`, FPR `0.0926`, Precision `0.3548`

## Limitations, Fairness, and Ethical Considerations
- **Fairness flag**: City selection ratio (`0.6495`, Delhi `0.1200` vs Mumbai `0.1848`) falls below `0.80` and Equal Opportunity difference is `0.2097`, partly amplified by small positive counts (`25-41` cancellations per city). City-calibrated thresholds can mitigate disparity at the trade-off of higher call cost or missed dispatches.
- **Human oversight**: Orders in the medium band (`0.12-0.35`) receive automated confirmation prompts while only the high-risk band (`>= 0.35`, ~27.6 orders/1,000) routes to human support calls.
- **Security**: `models/cancel_pipeline.joblib` must never be loaded from an untrusted source.
