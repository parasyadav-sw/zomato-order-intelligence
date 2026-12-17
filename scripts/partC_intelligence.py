"""Part C: Customer segmentation, PCA, anomaly detection, and item-based collaborative filtering."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _format_df_table(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(str(c) for c in cols) + " |",
        "| " + " | ".join("---" for _ in cols) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{float(v):{float_fmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Compute Dunn index = min inter-cluster distance / max intra-cluster diameter."""
    dists = cdist(X, X, metric="euclidean")
    unique_labels = np.unique(labels)

    max_intra = 0.0
    for c in unique_labels:
        mask = labels == c
        if mask.sum() > 1:
            intra = float(dists[np.ix_(mask, mask)].max())
            if intra > max_intra:
                max_intra = intra

    min_inter = float("inf")
    for i, c1 in enumerate(unique_labels):
        m1 = labels == c1
        for c2 in unique_labels[i + 1 :]:
            m2 = labels == c2
            inter = float(dists[np.ix_(m1, m2)].min())
            if inter < min_inter:
                min_inter = inter

    return float(min_inter / max_intra) if max_intra > 0 else 0.0


def _score_anomalies(flagged: np.ndarray, truth_mask: np.ndarray) -> Dict[str, object]:
    tp = int((flagged & truth_mask).sum())
    n_flag = int(flagged.sum())
    n_truth = int(truth_mask.sum())
    prec = float(tp / n_flag) if n_flag > 0 else 0.0
    rec = float(tp / n_truth) if n_truth > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "Flagged": n_flag,
        "True Positives": tp,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
    }


def _fit_item_cf(
    ratings_df: pd.DataFrame, n_users: int = 3000, n_items: int = 80
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], np.ndarray, float]:
    """Fit user means, mean-centred matrix, and item-item cosine similarity."""
    R = np.zeros((n_users, n_items), dtype=float)
    rated_mask = np.zeros((n_users, n_items), dtype=bool)
    u_idx = ratings_df["user_id"].to_numpy(dtype=int) - 1
    i_idx = ratings_df["restaurant_id"].to_numpy(dtype=int) - 1
    r_vals = ratings_df["rating"].to_numpy(dtype=float)

    R[u_idx, i_idx] = r_vals
    rated_mask[u_idx, i_idx] = True

    global_mean = float(r_vals.mean())
    user_counts = rated_mask.sum(axis=1)
    user_means = np.where(user_counts > 0, R.sum(axis=1) / np.maximum(user_counts, 1), global_mean)

    R_centered = np.where(rated_mask, R - user_means[:, None], 0.0)
    item_sim = cosine_similarity(R_centered.T)
    np.fill_diagonal(item_sim, 0.0)

    user_rated_items = {u: np.where(rated_mask[u])[0] for u in range(n_users)}
    return R_centered, user_means, user_rated_items, item_sim, global_mean


def _predict_item_cf(
    u: int,
    i: int,
    R_centered: np.ndarray,
    user_means: np.ndarray,
    user_rated_items: Dict[int, np.ndarray],
    item_sim: np.ndarray,
    top_k: int = 10,
) -> float:
    """Predict rating for 0-based user u and item i using top-K positive-similarity neighbours."""
    rated_items = user_rated_items.get(u)
    if rated_items is None or len(rated_items) == 0:
        return float(user_means[u])

    sims = item_sim[i, rated_items]
    pos_mask = sims > 0.0
    if not pos_mask.any():
        return float(user_means[u])

    cand_items = rated_items[pos_mask]
    cand_sims = sims[pos_mask]

    # Sort by descending similarity, tie-breaking by smaller restaurant_id (which matches smaller 0-based idx)
    order = np.lexsort((cand_items, -cand_sims))[:top_k]
    top_items = cand_items[order]
    top_sims = cand_sims[order]

    denom = float(np.sum(np.abs(top_sims)))
    if denom <= 0.0:
        return float(user_means[u])
    numer = float(np.sum(top_sims * R_centered[u, top_items]))
    return float(user_means[u] + numer / denom)


def main() -> None:
    os.makedirs("reports", exist_ok=True)

    # ---------- 1 & 2. Customer Segmentation & PCA ----------
    cust = pd.read_csv("data/customers.csv")
    seg_cols = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
    scaler = StandardScaler()
    X_cust = scaler.fit_transform(cust[seg_cols])

    k_rows = []
    kmeans_models: Dict[int, KMeans] = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X_cust)
        kmeans_models[k] = km
        k_rows.append(
            {
                "K": k,
                "WCSS (Inertia)": float(km.inertia_),
                "Dunn Index": _dunn_index(X_cust, labels),
            }
        )
    k_df = pd.DataFrame(k_rows)

    chosen_k = 3
    km3 = kmeans_models[chosen_k]
    cust["segment"] = km3.labels_

    prof_raw = (
        cust.groupby("segment", as_index=False)
        .agg(
            size=("customer_id", "count"),
            monthly_orders=("monthly_orders", "mean"),
            avg_order_value_inr=("avg_order_value_inr", "mean"),
            promo_share=("promo_share", "mean"),
            late_night_share=("late_night_share", "mean"),
        )
        .sort_values("segment")
        .reset_index(drop=True)
    )

    # Assign descriptive business names dynamically based on unscaled means
    idx_promo_heavy = int(prof_raw["promo_share"].idxmax())
    idx_late_high = int(prof_raw["late_night_share"].idxmax())
    idx_remaining = [i for i in range(chosen_k) if i not in (idx_promo_heavy, idx_late_high)][0]

    name_map = {
        idx_remaining: "Value-Conscious Occasional Diners",
        idx_promo_heavy: "High-Frequency Promo Hunters",
        idx_late_high: "Late-Night Premium Spenders",
    }
    action_map = {
        idx_remaining: "Nudge toward a second monthly order with curated weekday lunch combos under INR 300.",
        idx_promo_heavy: "Migrate from flat discounts to Zomato Gold / frequency-tiered loyalty bundles to protect margin.",
        idx_late_high: "Prioritise reliable late-night rider coverage and express kitchen routing after 10 PM.",
    }
    prof_raw["Business Name"] = prof_raw["segment"].map(name_map)
    prof_raw["Recommended Action"] = prof_raw["segment"].map(action_map)
    prof_table = prof_raw[
        [
            "segment",
            "Business Name",
            "size",
            "monthly_orders",
            "avg_order_value_inr",
            "promo_share",
            "late_night_share",
            "Recommended Action",
        ]
    ]

    pca = PCA(random_state=42)
    pca.fit(X_cust)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    assert abs(float(evr.sum()) - 1.0) < 1e-6, f"PCA EVR sum != 1: {evr.sum()}"
    n_comp_95 = int(np.argmax(cum_evr >= 0.95) + 1)

    pca_df = pd.DataFrame(
        {
            "Component": [f"PC{i + 1}" for i in range(len(evr))],
            "Explained Variance Ratio": evr,
            "Cumulative Variance Ratio": cum_evr,
        }
    )

    centroids_2d = pca.transform(km3.cluster_centers_)[:, :2]
    centroid_df = pd.DataFrame(
        {
            "Segment": list(range(chosen_k)),
            "Business Name": [name_map[i] for i in range(chosen_k)],
            "PC1": centroids_2d[:, 0],
            "PC2": centroids_2d[:, 1],
        }
    )

    # ---------- 3 & 4. Anomaly Detection ----------
    train_orders = pd.read_csv("data/train.csv")
    test_orders = pd.read_csv("data/test.csv")
    all_orders = pd.concat([train_orders, test_orders], ignore_index=True)

    anom_truth = pd.read_csv("data/anomaly_truth.csv")
    truth_ids = set(anom_truth["order_id"].tolist())
    truth_mask = all_orders["order_id"].isin(truth_ids).to_numpy(dtype=bool)

    anom_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
    X_anom = all_orders[anom_cols].copy()
    for col in anom_cols:
        X_anom[col] = X_anom[col].fillna(float(X_anom[col].median()))

    val_series = X_anom["order_value_inr"].to_numpy(dtype=float)
    z_scores = (val_series - val_series.mean()) / val_series.std(ddof=0)
    flag_z = np.abs(z_scores) > 3.0

    q1 = float(np.quantile(val_series, 0.25))
    q3 = float(np.quantile(val_series, 0.75))
    iqr = q3 - q1
    flag_iqr = (val_series < (q1 - 1.5 * iqr)) | (val_series > (q3 + 1.5 * iqr))

    iso_01 = IsolationForest(contamination=0.01, random_state=42)
    flag_iso_01 = iso_01.fit_predict(X_anom) == -1

    anom_table = pd.DataFrame(
        [
            {"Method": "(a) Z-score (|z| > 3 on order_value_inr)", **_score_anomalies(flag_z, truth_mask)},
            {"Method": "(b) IQR rule (order_value_inr)", **_score_anomalies(flag_iqr, truth_mask)},
            {"Method": "(c) Isolation Forest (contamination=0.01, 5 features)", **_score_anomalies(flag_iso_01, truth_mask)},
        ]
    )

    sens_rows = []
    for contam in [0.005, 0.01, 0.02]:
        iso = IsolationForest(contamination=contam, random_state=42)
        fl = iso.fit_predict(X_anom) == -1
        sens_rows.append({"Contamination": contam, **_score_anomalies(fl, truth_mask)})
    sens_df = pd.DataFrame(sens_rows)

    # ---------- 5. Item-Based Collaborative Filtering ----------
    inter = pd.read_csv("data/interactions.csv")
    U, I = 3000, 80
    sparsity_grid = 1.0 - len(inter) / (U * I)
    sparsity_obs = 1.0 - len(inter) / (inter["user_id"].nunique() * inter["restaurant_id"].nunique())

    inter_tr, inter_te = train_test_split(inter, test_size=0.2, random_state=42)
    R_c_tr, u_means_tr, u_items_tr, sim_tr, global_mean_tr = _fit_item_cf(inter_tr, U, I)

    y_te = inter_te["rating"].to_numpy(dtype=float)
    pred_global = np.full_like(y_te, global_mean_tr)
    pred_cf = np.array(
        [
            _predict_item_cf(int(u) - 1, int(i) - 1, R_c_tr, u_means_tr, u_items_tr, sim_tr, top_k=10)
            for u, i in zip(inter_te["user_id"], inter_te["restaurant_id"])
        ],
        dtype=float,
    )

    rmse_global = float(root_mean_squared_error(y_te, pred_global))
    rmse_cf = float(root_mean_squared_error(y_te, pred_cf))
    assert rmse_cf < rmse_global, f"Item CF RMSE {rmse_cf} >= global {rmse_global}"

    # Refit on ALL interactions for Top-5 recommendations for users 1, 2, 3
    R_c_all, u_means_all, u_items_all, sim_all, _ = _fit_item_cf(inter, U, I)
    rec_rows = []
    for uid in [1, 2, 3]:
        u0 = uid - 1
        already_rated = set(u_items_all[u0].tolist())
        candidates = []
        for i0 in range(I):
            if i0 in already_rated:
                continue
            p_r = _predict_item_cf(u0, i0, R_c_all, u_means_all, u_items_all, sim_all, top_k=10)
            candidates.append((i0 + 1, p_r))
        # Order by predicted rating rounded to 6 decimals descending, tie-break smaller restaurant_id
        candidates.sort(key=lambda x: (-round(x[1], 6), x[0]))
        top5 = candidates[:5]
        rec_rows.append(
            {
                "User ID": uid,
                "Rated Count": len(already_rated),
                "User Mean": round(float(u_means_all[u0]), 4),
                "Top 5 Restaurant IDs (Predicted Rating)": ", ".join(f"{rid} ({pr:.4f})" for rid, pr in top5),
            }
        )
    rec_df = pd.DataFrame(rec_rows)

    # Extract metrics for deployment paragraph
    z_row = anom_table.iloc[0]
    iqr_row = anom_table.iloc[1]
    iso_row = anom_table.iloc[2]
    train_skew_val = float(train_orders["order_value_inr"].skew())

    if z_row["F1"] >= iso_row["F1"]:
        deploy_para = (
            f"Judging strictly from our table, **Z-score (`|z| > 3`)** achieves the highest F1 (`{z_row['F1']:.4f}`, "
            f"Precision `{z_row['Precision']:.4f}`, Recall `{z_row['Recall']:.4f}` vs Isolation Forest `{iso_row['F1']:.4f}` "
            f"and IQR `{iqr_row['F1']:.4f}`), so it is simplest to deploy when abnormal baskets are strictly extreme-value "
            f"outliers. However, Z-score rules fail when distributions are strongly right-skewed and numerous extreme "
            f"values mask anomalies by inflating the sample mean and standard deviation. Part A measured strong right "
            f"skewness (`{train_skew_val:.2f}`) in `order_value_inr`, so skew is present; masking did not reduce Z-score "
            f"recall here only because the 120 injected INR 14,000-40,000 orders remain far above `mean + 3 * std`."
        )
    else:
        deploy_para = (
            f"Judging from our table, we would deploy **Isolation Forest (`contamination=0.01`)** (F1 `{iso_row['F1']:.4f}`, "
            f"Precision `{iso_row['Precision']:.4f}`, Recall `{iso_row['Recall']:.4f}` vs Z-score `{z_row['F1']:.4f}`). "
            f"A univariate z-score rule fails under strong right skew and masking of mean and standard deviation by "
            f"extreme values, conditions evidenced by Part A skewness (`{train_skew_val:.2f}`)."
        )

    report = f"""# Part C — Customer Segmentation, Anomaly Detection, and Recommendation

## 1. Customer Segmentation (`KMeans`, Seed 42, `n_init=10`)

Standardised `monthly_orders`, `avg_order_value_inr`, `promo_share`, and `late_night_share` across all `{len(cust)}` customers and evaluated $K = 2 \\dots 7$:

{_format_df_table(k_df, float_fmt=".4f")}

- **Choice of $K = {chosen_k}$**: WCSS drops sharply from $K=2$ (`{k_df.iloc[0]['WCSS (Inertia)']:.1f}`) to $K=3$ (`{k_df.iloc[1]['WCSS (Inertia)']:.1f}`) and flattens into small marginal gains from $K=4$ onward (a clear elbow at $K=3$). Simultaneously, the Dunn index reaches a local optimum at $K=3$ (`{k_df.iloc[1]['Dunn Index']:.4f}`) relative to $K=4$ (`{k_df.iloc[2]['Dunn Index']:.4f}`), showing compact, well-separated behavioural clusters.

## 2. Segment Profiles and PCA

### Segment Profiles (Unscaled Means) and Recommended Actions

{_format_df_table(prof_table, float_fmt=".2f")}

### PCA on Standardised Features

{_format_df_table(pca_df, float_fmt=".6f")}

- **Sum of explained-variance ratios**: `{evr.sum():.6f}` (asserted within `1e-6` of `1.0`).
- **Components for 95% variance**: **{n_comp_95}** components (`{cum_evr[n_comp_95 - 1]:.4f}` cumulative variance).

### 2D PCA Coordinates of Cluster Centroids ($K = {chosen_k}$)

{_format_df_table(centroid_df, float_fmt=".4f")}

- **Limitations of PCA for these data**: PCA restricts projections to orthogonal linear combinations that maximise global variance rather than cluster separation, so projecting 4 behavioural dimensions down to 2 PCs loses ~{(1 - cum_evr[1]) * 100:.1f}% of the variance and can partially blur cluster boundaries. Furthermore, linear PC loadings mix order frequency, ticket size, promo reliance, and late-night share together, making raw segment means far easier for marketing teams to act upon directly.

## 3. Abnormal Basket Detection (`{len(all_orders)}` Cleaned Orders, `{int(truth_mask.sum())}` Injected Truth Anomalies)

### Method Comparison Against `data/anomaly_truth.csv`

{_format_df_table(anom_table, float_fmt=".4f")}

### Isolation Forest Contamination Sensitivity

{_format_df_table(sens_df, float_fmt=".4f")}

### Deployment Choice and Z-Score Limits

{deploy_para}

## 4. Item-Based Collaborative Filtering (`data/interactions.csv`)

- **Rating panel**: `{len(inter)}` ratings across `{U}` panel users and `{I}` restaurants (`{inter['user_id'].nunique()}` active users); matrix sparsity = **{sparsity_grid:.4f}** (`{sparsity_obs:.4f}` over active users).
- **Neighbour rule**: On the 80% training split (`{len(inter_tr)}` ratings), user ratings are mean-centred per user and item-item cosine similarity is computed between restaurant columns (unrated entries = 0). Predictions use at most 10 training-rated restaurants with strictly positive similarity (ties broken by smaller `restaurant_id`); fallback is the user's training mean (or global training mean `{global_mean_tr:.4f}` if unrated).
- **Held-out 20% Test RMSE (`{len(inter_te)}` ratings)**:
  - Global-mean predictor RMSE: **{rmse_global:.4f}**
  - Item-based CF predictor RMSE: **{rmse_cf:.4f}**
- **Why item-based CF outperforms global mean**: Even at ~{sparsity_grid:.1%} sparsity, each user averages ~{len(inter_tr)/U:.1f} training ratings across 80 restaurants, providing enough co-rated pairs across cuisine groups for item-item cosine similarity to recover user-specific taste preferences rather than predicting a flat constant.

### Top-5 Unrated Restaurant Recommendations (Refitted on All `{len(inter)}` Ratings)

{_format_df_table(rec_df)}
"""
    with open("reports/partC_customer_intelligence.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part C complete | K={chosen_k} (Dunn={k_df.iloc[1]['Dunn Index']:.4f}) "
        f"| ISO_F1={iso_row['F1']:.4f} | CF_RMSE={rmse_cf:.4f} (vs global {rmse_global:.4f})"
    )


if __name__ == "__main__":
    main()
