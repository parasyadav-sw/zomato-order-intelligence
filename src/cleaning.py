"""Data loading, deterministic cleaning, splitting, outlier flagging, and imputation."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

AUDIT_MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")


def load_raw_orders(path: str = "data/orders.csv") -> pd.DataFrame:
    """Load raw orders preserving the literal 'NA' weather string for step 2 auditing."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_audit_missing(df: pd.DataFrame) -> int:
    """Count total missing cells across the four audited nullable columns."""
    return int(df[AUDIT_MISSING_COLS].isna().sum().sum())


def _parse_mixed_order_ts(series: pd.Series) -> pd.Series:
    """Parse order_ts using explicit format strings for ISO and day-first rows."""
    text = series.astype(str).str.strip()
    iso_mask = text.str.match(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$")
    dmy_mask = text.str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$")

    if not (iso_mask | dmy_mask).all():
        bad = text[~(iso_mask | dmy_mask)].head(5).tolist()
        raise ValueError(f"Unexpected order_ts format(s): {bad}")

    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    parsed.loc[iso_mask] = pd.to_datetime(text.loc[iso_mask], format="%Y-%m-%d %H:%M")
    parsed.loc[dmy_mask] = pd.to_datetime(text.loc[dmy_mask], format="%d/%m/%Y %H:%M")
    return parsed


def _parse_order_value(series: pd.Series) -> pd.Series:
    """Convert numeric or formatted 'INR 1,240' strings to float."""
    cleaned = (
        series.astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return cleaned.astype(float)


def clean_orders_with_audit(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict[str, object]]]:
    """Apply cleaning steps 1 to 4 in order and record row/missing counts after each step."""
    audit_log: List[Dict[str, object]] = [
        {
            "step": "Raw load",
            "rows": int(len(df)),
            "missing_cells": count_audit_missing(df),
            "notes": "Loaded with keep_default_na=False so literal 'NA' remains text",
        }
    ]

    # Cleaning step 1: remove exact duplicate rows, keeping first occurrence
    cleaned = df.drop_duplicates(keep="first").reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 1: Remove exact duplicates",
            "rows": int(len(cleaned)),
            "missing_cells": count_audit_missing(cleaned),
            "notes": f"Removed {len(df) - len(cleaned)} exact duplicate rows",
        }
    )

    # Cleaning step 2: standardise strings and convert literal 'NA' weather to missing
    cleaned["city"] = (
        cleaned["city"]
        .astype(str)
        .str.strip()
        .str.title()
        .replace({"Bangalore": "Bengaluru"})
    )
    cleaned["payment_mode"] = cleaned["payment_mode"].astype(str).str.strip().str.lower()
    cleaned["weather"] = cleaned["weather"].astype(str).str.strip()
    cleaned.loc[cleaned["weather"] == "NA", "weather"] = np.nan
    audit_log.append(
        {
            "step": "Step 2: Standardise strings and 'NA' weather",
            "rows": int(len(cleaned)),
            "missing_cells": count_audit_missing(cleaned),
            "notes": "Normalised city names/case; converted 'NA' weather strings to NaN",
        }
    )

    # Cleaning step 3: parse order_value_inr and order_ts with explicit formats
    cleaned["order_value_inr"] = _parse_order_value(cleaned["order_value_inr"])
    cleaned["order_ts"] = _parse_mixed_order_ts(cleaned["order_ts"])
    audit_log.append(
        {
            "step": "Step 3: Correct types (value & timestamps)",
            "rows": int(len(cleaned)),
            "missing_cells": count_audit_missing(cleaned),
            "notes": "Parsed 'INR x,xxx' floats and explicit %Y-%m-%d / %d/%m/%Y timestamps",
        }
    )

    # Cleaning step 4: remove impossible values (items == 0 or distance_km < 0)
    valid_items = cleaned["items"] >= 1
    valid_dist = cleaned["distance_km"].isna() | (cleaned["distance_km"] > 0)
    before_step4 = len(cleaned)
    cleaned = cleaned.loc[valid_items & valid_dist].reset_index(drop=True)
    audit_log.append(
        {
            "step": "Step 4: Remove impossible values",
            "rows": int(len(cleaned)),
            "missing_cells": count_audit_missing(cleaned),
            "notes": f"Removed {before_step4 - len(cleaned)} rows with items <= 0 or distance_km <= 0",
        }
    )

    return cleaned, audit_log


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning steps 1 to 4 and return the cleaned DataFrame."""
    cleaned, _ = clean_orders_with_audit(df)
    return cleaned


def assert_cleaned_orders(df: pd.DataFrame) -> None:
    """Run loud post-cleaning assertions required by Part A task 3."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows remain after cleaning"
    assert set(df["city"].unique()) == EXPECTED_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Found orders with items < 1"
    present_dist = df["distance_km"].dropna()
    assert (present_dist > 0).all(), "Found non-positive distance_km"
    assert df["order_ts"].notna().all(), "Found unparsed order_ts values"
    assert (df["order_ts"] >= TS_MIN).all() and (df["order_ts"] <= TS_MAX).all(), (
        "Found order_ts outside [2026-01-01 00:00, 2026-04-30 23:59]"
    )
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_value_inr"].notna().all(), "order_value_inr contains missing values"


def split_orders(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified 80/20 split on cancelled before any statistical estimation."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["cancelled"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def flag_outliers(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Flag order_value_inr IQR outliers using fences learned on train only."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = float(train_out["order_value_inr"].quantile(0.25))
    q3 = float(train_out["order_value_inr"].quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower) | (train_out["order_value_inr"] > upper)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower) | (test_out["order_value_inr"] > upper)
    ).astype(int)

    stats = {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": lower,
        "upper_fence": upper,
        "train_flagged": int(train_out["is_value_outlier"].sum()),
        "test_flagged": int(test_out["is_value_outlier"].sum()),
    }
    return train_out, test_out, stats


def impute_train_test(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Impute numeric columns with train medians and weather with train mode."""
    train_imp = train.copy()
    test_imp = test.copy()

    num_cols = [
        c for c in train_imp.columns
        if pd.api.types.is_numeric_dtype(train_imp[c])
    ]
    medians: Dict[str, float] = {}
    for col in num_cols:
        med = float(train_imp[col].median())
        medians[col] = med
        train_imp[col] = train_imp[col].fillna(med)
        test_imp[col] = test_imp[col].fillna(med)

    weather_mode = str(train_imp["weather"].mode(dropna=True).iloc[0])
    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Missing values remain in train_imputed"
    assert int(test_imp.isna().sum().sum()) == 0, "Missing values remain in test_imputed"

    fill_values: Dict[str, object] = {
        "distance_km_median": medians["distance_km"],
        "prep_time_min_median": medians["prep_time_min"],
        "rider_load_median": medians["rider_load"],
        "weather_mode": weather_mode,
    }
    return train_imp, test_imp, fill_values
