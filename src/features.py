"""Shared feature engineering and preprocessing pipelines for Part B and Part E."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
RESTAURANTS_PATH = REPO_ROOT / "data" / "restaurants.csv"

_RESTAURANTS_CACHE: Optional[pd.DataFrame] = None

NUMERIC_FEATURES: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak",
    "hour_sin",
    "hour_cos",
    "restaurant_freq",
    "dist_x_rain",
    "value_per_item",
]

CATEGORICAL_FEATURES: List[str] = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "dist_band",
]

MODEL_INPUT_COLUMNS: List[str] = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

LEAKAGE_REGISTER = [
    {
        "column": "order_id",
        "status": "Excluded",
        "reason": "Surrogate primary key assigned sequentially; carries no causal signal.",
    },
    {
        "column": "customer_id",
        "status": "Excluded",
        "reason": "High-cardinality identifier; excluded to avoid ID memorisation and cold-start failure.",
    },
    {
        "column": "order_ts",
        "status": "Excluded (transformed)",
        "reason": "Raw timestamp replaced by order-time calendar features: hour, is_peak, hour_sin, hour_cos.",
    },
    {
        "column": "restaurant_id",
        "status": "Excluded (transformed)",
        "reason": "Raw ID replaced by training-only frequency encoding (restaurant_freq) and restaurants.csv attributes.",
    },
    {
        "column": "prep_time_min",
        "status": "Excluded",
        "reason": "Actual kitchen preparation duration is observed only after cooking finishes, not at order placement; replaced by restaurant avg_prep_min.",
    },
    {
        "column": "rider_load",
        "status": "Kept",
        "reason": "Live zone dispatch queue count is observable by the platform at checkout / ETA quote time.",
    },
    {
        "column": "delivery_time_min",
        "status": "Target (Stage 1) / Excluded (Stage 2)",
        "reason": "Target variable for ETA regression; post-delivery outcome unavailable at order time for cancellation risk.",
    },
    {
        "column": "cancelled",
        "status": "Excluded (Stage 1) / Target (Stage 2)",
        "reason": "Post-order outcome unknown when quoting ETA; target variable for Stage 2 cancellation classifier.",
    },
    {
        "column": "refund_issued",
        "status": "Excluded",
        "reason": "Post-outcome target leakage recorded only after cancellation or refund settlement.",
    },
    {
        "column": "is_value_outlier",
        "status": "Excluded",
        "reason": "Audit flag derived from order_value_inr fences in Part A; excluded to prevent redundant flag dependence.",
    },
]


def _get_restaurants() -> pd.DataFrame:
    global _RESTAURANTS_CACHE
    if _RESTAURANTS_CACHE is None:
        _RESTAURANTS_CACHE = pd.read_csv(RESTAURANTS_PATH)
    return _RESTAURANTS_CACHE


def compute_restaurant_freq(train_df: pd.DataFrame) -> Dict[int, int]:
    """Compute training-only frequency encoding lookup for restaurant_id."""
    counts = train_df["restaurant_id"].value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def build_features(df: pd.DataFrame, freq_counts: Dict[int, int]) -> pd.DataFrame:
    """Deterministic feature engineering applied identically in training and serving."""
    work = df.copy()

    # (a) Join restaurant metadata without duplicating columns
    rest_cols = ["cuisine", "rating", "avg_prep_min", "price_tier"]
    missing_rest = [c for c in rest_cols if c not in work.columns]
    if missing_rest:
        rest = _get_restaurants()[["restaurant_id"] + missing_rest]
        work = work.merge(rest, on="restaurant_id", how="left")

    # (b) Extract hour and peak-hour flag (19 to 21 inclusive)
    ts = pd.to_datetime(work["order_ts"])
    hour = ts.dt.hour.astype(float)
    work["hour"] = hour
    work["is_peak"] = ((hour >= 19.0) & (hour <= 21.0)).astype(float)

    # (c) Cyclical hour encoding
    work["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)

    # (d) Training-only frequency encoding for restaurant_id
    rid_int = pd.to_numeric(work["restaurant_id"], errors="coerce")
    work["restaurant_freq"] = rid_int.map(freq_counts).fillna(0.0).astype(float)

    # (e) Interaction feature (distance * rain indicator) and binned distance feature
    is_rain = work["weather"].isin(["rain", "heavy_rain"]).astype(float)
    is_rain = np.where(work["weather"].isna(), np.nan, is_rain)
    dist = pd.to_numeric(work["distance_km"], errors="coerce")
    work["dist_x_rain"] = dist * is_rain
    work["value_per_item"] = (
        pd.to_numeric(work["order_value_inr"], errors="coerce")
        / pd.to_numeric(work["items"], errors="coerce").clip(lower=1.0)
    )

    dist_band = pd.Series(np.nan, index=work.index, dtype=object)
    valid_dist = dist.notna()
    dist_band.loc[valid_dist & (dist <= 3.0)] = "short"
    dist_band.loc[valid_dist & (dist > 3.0) & (dist <= 7.0)] = "medium"
    dist_band.loc[valid_dist & (dist > 7.0)] = "long"
    work["dist_band"] = dist_band

    ordered_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return work[ordered_cols]


def make_feature_transformer(freq_counts: Dict[int, int]) -> FunctionTransformer:
    """Create picklable FunctionTransformer embedding training restaurant frequencies."""
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)


def make_preprocessor(drop_first: bool = False) -> ColumnTransformer:
    """Build imputation + scaling + one-hot preprocessing ColumnTransformer."""
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    ohe_drop = "first" if drop_first else None
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    drop=ohe_drop,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_eta_val_split(
    train_df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Single canonical 80/20 ETA validation split reused across Stage 1."""
    from sklearn.model_selection import train_test_split

    tr, val = train_test_split(train_df, test_size=test_size, random_state=random_state)
    return tr.reset_index(drop=True), val.reset_index(drop=True)
