# Part C — Customer Segmentation, Anomaly Detection, and Recommendation

## 1. Customer Segmentation (`KMeans`, Seed 42, `n_init=10`)

Standardised `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` across all `1800` customers and evaluated $K = 2 \dots 7$:

| K | WCSS (Inertia) | Dunn Index |
| --- | --- | --- |
| 2.0000 | 3587.0425 | 0.1740 |
| 3.0000 | 900.6426 | 0.3342 |
| 4.0000 | 811.7905 | 0.0108 |
| 5.0000 | 741.7513 | 0.0138 |
| 6.0000 | 702.1487 | 0.0282 |
| 7.0000 | 667.2131 | 0.0282 |

- **Choice of $K = 3$**: WCSS drops sharply from $K=2$ (`3587.0`) to $K=3$ (`900.6`) and flattens into small marginal gains from $K=4$ onward (a clear elbow at $K=3$). Simultaneously, the Dunn index reaches a local optimum at $K=3$ (`0.3342`) relative to $K=4$ (`0.0108`), showing compact, well-separated behavioural clusters.

## 2. Segment Profiles and PCA

### Segment Profiles (Unscaled Means) and Recommended Actions

| segment | Business Name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | Recommended Action |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Late-Night Premium Spenders | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Prioritise reliable late-night rider coverage and express kitchen routing after 10 PM. |
| 1 | Value-Conscious Occasional Diners | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Nudge toward a second monthly order with curated weekday lunch combos under INR 300. |
| 2 | High-Frequency Promo Hunters | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Migrate from flat discounts to Zomato Gold / frequency-tiered loyalty bundles to protect margin. |

### PCA on Standardised Features

| Component | Explained Variance Ratio | Cumulative Variance Ratio |
| --- | --- | --- |
| PC1 | 0.534105 | 0.534105 |
| PC2 | 0.404573 | 0.938679 |
| PC3 | 0.033699 | 0.972378 |
| PC4 | 0.027622 | 1.000000 |

- **Sum of explained-variance ratios**: `1.000000` (asserted within `1e-6` of `1.0`).
- **Components for 95% variance**: **3** components (`0.9724` cumulative variance).

### 2D PCA Coordinates of Cluster Centroids ($K = 3$)

| Segment | Business Name | PC1 | PC2 |
| --- | --- | --- | --- |
| 0 | Late-Night Premium Spenders | 1.4340 | 2.2305 |
| 1 | Value-Conscious Occasional Diners | -1.5106 | 0.0398 |
| 2 | High-Frequency Promo Hunters | 1.2697 | -1.2700 |

- **Limitations of PCA for these data**: PCA restricts projections to orthogonal linear combinations that maximise global variance rather than cluster separation, so projecting 4 behavioural dimensions down to 2 PCs loses ~6.1% of the variance and can partially blur cluster boundaries. Furthermore, linear PC loadings mix order frequency, ticket size, promo reliance, and late-night share together, making raw segment means far easier for marketing teams to act upon directly.

## 3. Abnormal Basket Detection (`11960` Cleaned Orders, `120` Injected Truth Anomalies)

### Method Comparison Against `data/anomaly_truth.csv`

| Method | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| (a) Z-score (|z| > 3 on order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) Isolation Forest (contamination=0.01, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

### Isolation Forest Contamination Sensitivity

| Contamination | Flagged | True Positives | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| 0.0050 | 60.0000 | 60.0000 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120.0000 | 117.0000 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240.0000 | 120.0000 | 0.5000 | 1.0000 | 0.6667 |

### Deployment Choice and Z-Score Limits

Judging strictly from our table, **Z-score (`|z| > 3`)** achieves the highest F1 (`1.0000`, Precision `1.0000`, Recall `1.0000` vs Isolation Forest `0.9750` and IQR `0.8696`), so it is simplest to deploy when abnormal baskets are strictly extreme-value outliers. However, Z-score rules fail when distributions are strongly right-skewed and numerous extreme values mask anomalies by inflating the sample mean and standard deviation. Part A measured strong right skewness (`10.58`) in `order_value_inr`, so skew is present; masking did not reduce Z-score recall here only because the 120 injected INR 14,000-40,000 orders remain far above `mean + 3 * std`.

## 4. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Rating panel**: `19694` ratings across `3000` panel users and `80` restaurants (`2996` active users); matrix sparsity = **0.9179** (`0.9178` over active users).
- **Neighbour rule**: On the 80% training split (`15755` ratings), user ratings are mean-centred per user and item-item cosine similarity is computed between restaurant columns (unrated entries = 0). Predictions use at most 10 training-rated restaurants with strictly positive similarity (ties broken by smaller `restaurant_id`); fallback is the user's training mean (or global training mean `2.9384` if unrated).
- **Held-out 20% Test RMSE (`3939` ratings)**:
  - Global-mean predictor RMSE: **1.1751**
  - Item-based CF predictor RMSE: **1.0055**
- **Why item-based CF outperforms global mean**: Even at ~91.8% sparsity, each user averages ~5.3 training ratings across 80 restaurants, providing enough co-rated pairs across cuisine groups for item-item cosine similarity to recover user-specific taste preferences rather than predicting a flat constant.

### Top-5 Unrated Restaurant Recommendations (Refitted on All `19694` Ratings)

| User ID | Rated Count | User Mean | Top 5 Restaurant IDs (Predicted Rating) |
| --- | --- | --- | --- |
| 1 | 7 | 2.1429 | 71 (2.4691), 58 (2.3439), 56 (2.2886), 46 (2.2824), 6 (2.2787) |
| 2 | 6 | 3.0000 | 42 (4.7815), 68 (4.7236), 10 (4.6988), 8 (4.6801), 59 (4.6446) |
| 3 | 3 | 2.6667 | 1 (4.0000), 11 (4.0000), 12 (4.0000), 13 (4.0000), 14 (4.0000) |
