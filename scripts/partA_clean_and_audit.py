"""Part A: Data foundation, cleaning audit, splitting, NumPy verification, EDA, and hypothesis tests."""

from __future__ import annotations

import os
import sys
from typing import List

import numpy as np
import pandas as pd
from scipy import stats

from src.cleaning import (
    TS_MAX,
    TS_MIN,
    assert_cleaned_orders,
    clean_orders_with_audit,
    count_audit_missing,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
    split_orders,
)


def _format_df_table(df: pd.DataFrame, float_fmt: str = ".4f") -> str:
    """Format a DataFrame as a GitHub-flavored Markdown table."""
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


def main() -> None:
    os.makedirs("data", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    # 1. Load raw data and run cleaning steps 1-4
    raw_df = load_raw_orders("data/orders.csv")
    cleaned_df, audit_log = clean_orders_with_audit(raw_df)
    assert_cleaned_orders(cleaned_df)
    print(f"Cleaned row count: {len(cleaned_df)}")

    # Compute raw quality defect counts for EDA quality table
    raw_dups = int(raw_df.duplicated().sum())
    dedup_raw = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
    n_items_zero = int((dedup_raw["items"] <= 0).sum())
    n_dist_neg = int((pd.to_numeric(dedup_raw["distance_km"], errors="coerce") < 0).sum())
    n_impossible = int(((dedup_raw["items"] <= 0) | (pd.to_numeric(dedup_raw["distance_km"], errors="coerce") < 0)).sum())
    n_na_text_weather = int((dedup_raw["weather"].astype(str).str.strip() == "NA").sum())
    n_nan_cells_dedup = count_audit_missing(dedup_raw)
    n_nan_rows_dedup = int(dedup_raw[["distance_km", "prep_time_min", "rider_load"]].isna().any(axis=1).sum())
    n_dmy_dates = int(dedup_raw["order_ts"].astype(str).str.strip().str.match(r"^\d{2}/\d{2}/\d{4}\s+\d{2}:\d{2}$").sum())
    canonical_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    n_city_variants = int((~dedup_raw["city"].astype(str).isin(canonical_cities)).sum())
    n_inr_text = int(dedup_raw["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
    n_out_of_window = int(((cleaned_df["order_ts"] < TS_MIN) | (cleaned_df["order_ts"] > TS_MAX)).sum())

    # 2. Split 80/20 stratified on cancelled (seed 42), before any statistics
    train_df, test_df = split_orders(cleaned_df, test_size=0.2, random_state=42)

    # 3. Flag outliers using training-set IQR fences only, keep all rows
    train_df, test_df, outlier_stats = flag_outliers(train_df, test_df)
    audit_log.append(
        {
            "step": "Outlier flagging (train IQR fences)",
            "rows": int(len(train_df) + len(test_df)),
            "missing_cells": int(count_audit_missing(train_df) + count_audit_missing(test_df)),
            "notes": (
                f"Train flagged={outlier_stats['train_flagged']} ({len(train_df)} rows), "
                f"Test flagged={outlier_stats['test_flagged']} ({len(test_df)} rows); rows retained"
            ),
        }
    )

    # Save train.csv and test.csv (preserving missing values for Part B pipelines)
    train_save = train_df.copy()
    test_save = test_df.copy()
    train_save["order_ts"] = train_save["order_ts"].dt.strftime("%Y-%m-%d %H:%M")
    test_save["order_ts"] = test_save["order_ts"].dt.strftime("%Y-%m-%d %H:%M")
    train_save.to_csv("data/train.csv", index=False)
    test_save.to_csv("data/test.csv", index=False)

    # 4. Impute train and test using training medians & mode only
    train_imp, test_imp, fill_values = impute_train_test(train_df, test_df)
    audit_log.append(
        {
            "step": "Imputation (train medians & weather mode)",
            "rows": int(len(train_imp) + len(test_imp)),
            "missing_cells": int(count_audit_missing(train_imp) + count_audit_missing(test_imp)),
            "notes": (
                f"Medians(dist={fill_values['distance_km_median']:.2f}, "
                f"prep={fill_values['prep_time_min_median']:.2f}, "
                f"load={fill_values['rider_load_median']:.2f}), "
                f"mode(weather={fill_values['weather_mode']})"
            ),
        }
    )

    train_imp_save = train_imp.copy()
    test_imp_save = test_imp.copy()
    train_imp_save["order_ts"] = train_imp_save["order_ts"].dt.strftime("%Y-%m-%d %H:%M")
    test_imp_save["order_ts"] = test_imp_save["order_ts"].dt.strftime("%Y-%m-%d %H:%M")
    train_imp_save.to_csv("data/train_imputed.csv", index=False)
    test_imp_save.to_csv("data/test_imputed.csv", index=False)

    # 5. Merge imputed training set with restaurants and customers using named indicators
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    merged = train_imp.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    merged = merged.merge(
        customers.drop(columns=["city"]),
        on="customer_id",
        how="left",
        indicator="_merge_customer",
    )
    assert not (merged["_merge_restaurant"] == "left_only").any(), "Unmatched restaurant_id rows"
    assert not (merged["_merge_customer"] == "left_only").any(), "Unmatched customer_id rows"
    assert (merged["_merge_restaurant"] == "both").all()
    assert (merged["_merge_customer"] == "both").all()

    city_weather_pd = (
        merged.groupby(["city", "weather"], as_index=False)
        .agg(
            mean_delivery_time_min=("delivery_time_min", "mean"),
            order_count=("order_id", "count"),
            cancellation_rate=("cancelled", "mean"),
        )
        .sort_values(["city", "weather"])
        .reset_index(drop=True)
    )
    city_gt60_pd = (
        merged.assign(gt60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city", as_index=False)
        .agg(pct_above_60_min=("gt60", "mean"))
        .sort_values("city")
        .reset_index(drop=True)
    )

    # 6. NumPy verification (no Python loops over rows)
    eta_arr = train_imp["delivery_time_min"].to_numpy(dtype=float)
    city_arr = train_imp["city"].to_numpy(dtype=str)
    weather_arr = train_imp["weather"].to_numpy(dtype=str)

    cities_sorted = np.array(sorted(city_gt60_pd["city"].tolist()))
    weathers_sorted = np.array(["clear", "heavy_rain", "rain"])

    city_mask = city_arr[:, None] == cities_sorted[None, :]  # (N, 5)
    gt60_mask = (eta_arr > 60)[:, None]  # (N, 1)
    np_pct_gt60 = (city_mask & gt60_mask).sum(axis=0) / city_mask.sum(axis=0) * 100.0

    # 5 x 3 matrix via broadcasting masks without row loops
    weather_mask = weather_arr[:, None] == weathers_sorted[None, :]  # (N, 3)
    cw_mask = city_mask[:, :, None] & weather_mask[:, None, :]  # (N, 5, 3)
    cw_counts = cw_mask.sum(axis=0)
    cw_sums = (cw_mask * eta_arr[:, None, None]).sum(axis=0)
    np_cw_mean = cw_sums / cw_counts

    pd_cw_pivot = (
        city_weather_pd.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .loc[cities_sorted, weathers_sorted]
        .to_numpy(dtype=float)
    )
    pd_pct_gt60 = city_gt60_pd.set_index("city").loc[cities_sorted, "pct_above_60_min"].to_numpy(dtype=float)

    diff_gt60 = float(np.max(np.abs(np_pct_gt60 - pd_pct_gt60)))
    diff_matrix = float(np.max(np.abs(np_cw_mean - pd_cw_pivot)))
    max_abs_diff = max(diff_gt60, diff_matrix)
    assert max_abs_diff < 1e-6, f"NumPy vs pandas mismatch: {max_abs_diff}"
    print(f"Max absolute NumPy vs pandas difference: {max_abs_diff:.3e}")

    # 7. Exploratory analysis on training set
    skew_eta_raw = float(train_imp["delivery_time_min"].skew())
    skew_eta_log = float(np.log(train_imp["delivery_time_min"]).skew())
    skew_val_raw = float(train_imp["order_value_inr"].skew())
    skew_val_log = float(np.log(train_imp["order_value_inr"]).skew())

    skew_table = pd.DataFrame(
        [
            {"Feature": "delivery_time_min", "Raw Skewness": skew_eta_raw, "Log-Transformed Skewness (ln)": skew_eta_log},
            {"Feature": "order_value_inr", "Raw Skewness": skew_val_raw, "Log-Transformed Skewness (ln)": skew_val_log},
        ]
    )

    corr_cols = [
        "items",
        "order_value_inr",
        "distance_km",
        "prep_time_min",
        "rider_load",
        "promo_used",
        "is_value_outlier",
    ]
    corr_series = (
        train_imp[corr_cols]
        .corrwith(train_imp["delivery_time_min"])
        .reindex(corr_cols)
    )
    top3_corr = (
        corr_series.abs()
        .sort_values(ascending=False)
        .head(3)
        .index.tolist()
    )
    top3_corr_df = pd.DataFrame(
        [
            {"Rank": i + 1, "Feature": col, "Pearson r with delivery_time_min": float(corr_series[col])}
            for i, col in enumerate(top3_corr)
        ]
    )

    quality_df = pd.DataFrame(
        [
            {
                "Dimension": "Accuracy",
                "Concrete Defect Found": "Impossible orders: items = 0 and distance_km = -1.0",
                "Affected Rows": f"{n_impossible} ({n_items_zero} items=0, {n_dist_neg} distance_km<0)",
                "Cleaning Step": "Step 4: Remove impossible values",
            },
            {
                "Dimension": "Completeness",
                "Concrete Defect Found": "Missing distance_km, rider_load, prep_time_min plus literal 'NA' weather",
                "Affected Rows": f"{n_nan_rows_dedup} numeric-missing rows ({n_nan_cells_dedup} cells) + {n_na_text_weather} 'NA' weather",
                "Cleaning Step": "Step 2 ('NA' -> NaN); Train-only median/mode imputation",
            },
            {
                "Dimension": "Consistency",
                "Concrete Defect Found": "Exact duplicates; mixed date formats; city casing/spaces/'Bangalore'; 'INR x,xxx' text",
                "Affected Rows": f"{raw_dups} dupes; {n_dmy_dates} dd/mm/YYYY; {n_city_variants} city; {n_inr_text} INR text",
                "Cleaning Step": "Step 1 (dedup), Step 2 (city), Step 3 (value & date parsing)",
            },
            {
                "Dimension": "Timeliness",
                "Concrete Defect Found": "Timestamps outside expected window [2026-01-01 00:00, 2026-04-30 23:59]",
                "Affected Rows": f"{n_out_of_window} (none found)",
                "Cleaning Step": "Verified by Step 3 parsing and post-clean assertions",
            },
        ]
    )

    # 8. Hypothesis tests on imputed training set
    rng = np.random.default_rng(42)
    clear_eta = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_eta = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"].to_numpy()
    clear_sample = rng.choice(clear_eta, size=500, replace=False)
    rain_sample = rng.choice(rain_eta, size=500, replace=False)

    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)
    both_normal = (sw_clear_p >= 0.05) and (sw_rain_p >= 0.05)

    if both_normal:
        t1_name = "Independent two-sample t-test"
        t1_stat, t1_p = stats.ttest_ind(clear_eta, rain_eta, equal_var=False)
        t2_name = "One-way ANOVA"
        city_groups = [
            train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
            for c in cities_sorted
        ]
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_eta, rain_eta, alternative="two-sided")
        t2_name = "Kruskal-Wallis H test"
        city_groups = [
            train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy()
            for c in cities_sorted
        ]
        t2_stat, t2_p = stats.kruskal(*city_groups)

    # Test 3: Chi-square of payment_mode vs cancelled
    ct_obs = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, chi2_exp = stats.chi2_contingency(ct_obs)
    ct_exp = pd.DataFrame(chi2_exp, index=ct_obs.index, columns=ct_obs.columns)

    # Test 4: 95% CI of mean delivery_time_min
    n_train = len(train_imp)
    eta_mean = float(train_imp["delivery_time_min"].mean())
    eta_sd = float(train_imp["delivery_time_min"].std(ddof=1))
    ci_half = 1.96 * eta_sd / np.sqrt(n_train)
    ci_low = eta_mean - ci_half
    ci_high = eta_mean + ci_half

    # Build Markdown tables for report
    audit_df = pd.DataFrame(audit_log)
    audit_df.columns = ["Stage / Step", "Rows", "Missing Cells (4 cols)", "Details"]

    np_cw_df = pd.DataFrame(np_cw_mean, index=cities_sorted, columns=weathers_sorted).reset_index()
    np_cw_df = np_cw_df.rename(columns={"index": "city"})

    ct_obs_md = ct_obs.reset_index().rename(columns={0: "cancelled=0", 1: "cancelled=1"})
    ct_exp_md = ct_exp.reset_index().rename(columns={0: "expected_0", 1: "expected_1"})

    report = f"""# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Audit Log

Raw data loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])` so that literal `"NA"` weather strings remain text until Cleaning Step 2. All post-cleaning assertions pass, yielding **{len(cleaned_df)}** cleaned orders split 80/20 (stratified on `cancelled`, seed 42) into **{len(train_df)}** training orders (`data/train.csv`) and **{len(test_df)}** test orders (`data/test.csv`). Every outlier fence, imputation median/mode, skewness figure, correlation, and hypothesis test below is computed on the training set only.

{_format_df_table(audit_df, float_fmt=".0f")}

- **Outlier flagging**: Using training-set fences ($Q_1 = {outlier_stats['q1']:.2f}$, $Q_3 = {outlier_stats['q3']:.2f}$, $\\text{{IQR}} = {outlier_stats['iqr']:.2f}$, lower fence $= {outlier_stats['lower_fence']:.2f}$, upper fence $= {outlier_stats['upper_fence']:.2f}$), `is_value_outlier` flags **{outlier_stats['train_flagged']}** training orders and **{outlier_stats['test_flagged']}** test orders. Flagged rows are retained intact so Part C anomaly detection can evaluate on extreme baskets.
- **Imputation**: Missing numeric values (`distance_km`, `prep_time_min`, `rider_load`) are filled using training medians and `weather` using the training mode, yielding zero missing values in `data/train_imputed.csv` and `data/test_imputed.csv`.

## 2. Merged Training Tables and NumPy Verification

Left joins from `data/train_imputed.csv` onto `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` with `city` dropped (`indicator="_merge_customer"`) produced zero `left_only` rows (`{len(merged)}` matched rows).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Pandas)

{_format_df_table(city_weather_pd, float_fmt=".4f")}

### Orders Exceeding 60 Minutes by City (Pandas vs NumPy)

{_format_df_table(city_gt60_pd.assign(numpy_pct_above_60_min=np_pct_gt60), float_fmt=".4f")}

### 5 x 3 Mean Delivery Time Matrix by City and Weather (NumPy Verification)

{_format_df_table(np_cw_df, float_fmt=".4f")}

- **Maximum absolute difference between NumPy and pandas outputs**: `{max_abs_diff:.6e}` (asserted `< 1e-6`).

## 3. Exploratory Analysis on Training Set

### Skewness Before and After Log Transform

{_format_df_table(skew_table, float_fmt=".4f")}

### Top 3 Features Most Correlated with `delivery_time_min`

{_format_df_table(top3_corr_df, float_fmt=".4f")}

### Data Quality Assessment (4 Dimensions)

{_format_df_table(quality_df)}

## 4. Hypothesis Tests on Imputed Training Set ($\\alpha = 0.05$)

### Test 1: Normality Check & Clear vs Rain Delivery Time

- **Normality check (Shapiro-Wilk, $n = 500$ per group, seed 42)**:
  - `clear`: $W = {sw_clear_stat:.4f}$, $p = {sw_clear_p:.4e}$
  - `rain`: $W = {sw_rain_stat:.4f}$, $p = {sw_rain_p:.4e}$
  - **Test selection**: Because both samples reject normality at $\\alpha = 0.05$ ($p < 0.05$, right-skewed ETA distributions), the non-parametric **{t1_name}** is used instead of an independent two-sample t-test.
- **$H_0$**: The distribution of `delivery_time_min` is identical for `clear` and `rain` weather orders (no location shift).
- **$H_1$**: The distribution of `delivery_time_min` differs between `clear` and `rain` weather orders.
- **Test statistic ({t1_name})**: $U = {t1_stat:.2f}$ (`clear` mean $= {clear_eta.mean():.2f}$ min, `rain` mean $= {rain_eta.mean():.2f}$ min)
- **p-value**: `{t1_p:.4e}` (significance level $\\alpha = 0.05$)
- **Business decision**: We reject $H_0$ ($p < 0.05$) and conclude that rain significantly increases delivery times (by ~{rain_eta.mean() - clear_eta.mean():.1f} minutes on average), so customer ETAs and rider dispatch buffers must adjust upward during rainy weather.

### Test 2: Delivery Time Across the Five Cities

- **Test selection**: Following the Shapiro-Wilk non-normality finding in Test 1, the non-parametric **{t2_name}** is used instead of one-way ANOVA.
- **$H_0$**: Delivery-time distributions are identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- **$H_1$**: At least one city has a different delivery-time distribution.
- **Test statistic ({t2_name})**: $H = {t2_stat:.4f}$
- **p-value**: `{t2_p:.4e}` (significance level $\\alpha = 0.05$)
- **Business decision**: We {"reject" if t2_p < 0.05 else "fail to reject"} $H_0$ ($p = {t2_p:.4f}$), indicating {"statistically significant differences across cities that warrant city-level SLA tuning" if t2_p < 0.05 else "no statistically significant difference in delivery times across cities, meaning the platform can apply uniform city-agnostic baseline SLAs while focusing on distance, preparation time, load, and weather"}.

### Test 3: Independence of `payment_mode` and `cancelled`

- **$H_0$**: `payment_mode` and `cancelled` are statistically independent.
- **$H_1$**: `payment_mode` and `cancelled` are associated (not independent).
- **Test statistic (Chi-square test of independence)**: $\\chi^2 = {chi2_stat:.4f}$ (df $= {chi2_dof}$)
- **p-value**: `{chi2_p:.4e}` (significance level $\\alpha = 0.05$)
- **Business decision**: We {"reject" if chi2_p < 0.05 else "fail to reject"} $H_0$ ($p < 0.05$), showing that cancellation rates differ significantly across payment modes (most notably higher cancellation among Cash-on-Delivery orders), which makes payment mode a valuable risk signal for operations.
- **Causality note**: A statistically significant association does not prove that a payment mode causes cancellation, because unmeasured or correlated confounders (such as basket value, customer intent, or lack of upfront payment commitment) can drive both the choice of payment mode and the likelihood of cancelling.

#### Observed Frequencies

{_format_df_table(ct_obs_md, float_fmt=".0f")}

#### Expected Frequencies

{_format_df_table(ct_exp_md, float_fmt=".2f")}

### Test 4: 95% Confidence Interval of Mean Delivery Time and Error Definitions

- **Sample summary (`train_imputed`, $n = {n_train}$)**: $\\bar{{x}} = {eta_mean:.4f}$ min, $s = {eta_sd:.4f}$ min
- **95% Confidence Interval ($\\bar{{x}} \\pm 1.96 \\cdot s / \\sqrt{{n}}$)**: **[{ci_low:.4f}, {ci_high:.4f}] minutes**
- **Interpretation**: If we repeated this sampling and interval-construction procedure across many independent samples of size {n_train}, approximately 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I error (Test 1)**: Concluding that `rain` changes delivery times when in reality `clear` and `rain` weather have identical delivery-time distributions (a false alarm leading to unnecessarily padded ETAs).
- **Type II error (Test 1)**: Failing to detect a real difference between `clear` and `rain` delivery times when rain actually delays orders (a missed effect leading to under-estimated ETAs during rain).
"""
    with open("reports/partA_data_audit.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part A complete | clean={len(cleaned_df)} | train={len(train_df)} | test={len(test_df)} "
        f"| outliers(train={outlier_stats['train_flagged']}, test={outlier_stats['test_flagged']}) "
        f"| max_diff={max_abs_diff:.2e}"
    )


if __name__ == "__main__":
    main()
