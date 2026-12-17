# Part A — Data Foundation and Statistical Audit

## 1. Cleaning Audit Log

Raw data loaded with `pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])` so that literal `"NA"` weather strings remain text until Cleaning Step 2. All post-cleaning assertions pass, yielding **11960** cleaned orders split 80/20 (stratified on `cancelled`, seed 42) into **9568** training orders (`data/train.csv`) and **2392** test orders (`data/test.csv`). Every outlier fence, imputation median/mode, skewness figure, correlation, and hypothesis test below is computed on the training set only.

| Stage / Step | Rows | Missing Cells (4 cols) | Details |
| --- | --- | --- | --- |
| Raw load | 12400 | 1245 | Loaded with keep_default_na=False so literal 'NA' remains text |
| Step 1: Remove exact duplicates | 12000 | 1200 | Removed 400 exact duplicate rows |
| Step 2: Standardise strings and 'NA' weather | 12000 | 1440 | Normalised city names/case; converted 'NA' weather strings to NaN |
| Step 3: Correct types (value & timestamps) | 12000 | 1440 | Parsed 'INR x,xxx' floats and explicit %Y-%m-%d / %d/%m/%Y timestamps |
| Step 4: Remove impossible values | 11960 | 1437 | Removed 40 rows with items <= 0 or distance_km <= 0 |
| Outlier flagging (train IQR fences) | 11960 | 1437 | Train flagged=124 (9568 rows), Test flagged=30 (2392 rows); rows retained |
| Imputation (train medians & weather mode) | 11960 | 0 | Medians(dist=3.56, prep=18.20, load=2.00), mode(weather=clear) |

- **Outlier flagging**: Using training-set fences ($Q_1 = 404.00$, $Q_3 = 1066.00$, $\text{IQR} = 662.00$, lower fence $= -589.00$, upper fence $= 2059.00$), `is_value_outlier` flags **124** training orders and **30** test orders. Flagged rows are retained intact so Part C anomaly detection can evaluate on extreme baskets.
- **Imputation**: Missing numeric values (`distance_km`, `prep_time_min`, `rider_load`) are filled using training medians and `weather` using the training mode, yielding zero missing values in `data/train_imputed.csv` and `data/test_imputed.csv`.

## 2. Merged Training Tables and NumPy Verification

Left joins from `data/train_imputed.csv` onto `data/restaurants.csv` (`indicator="_merge_restaurant"`) and `data/customers.csv` with `city` dropped (`indicator="_merge_customer"`) produced zero `left_only` rows (`9568` matched rows).

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather (Pandas)

| city | weather | mean_delivery_time_min | order_count | cancellation_rate |
| --- | --- | --- | --- | --- |
| Bengaluru | clear | 51.6830 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### Orders Exceeding 60 Minutes by City (Pandas vs NumPy)

| city | pct_above_60_min | numpy_pct_above_60_min |
| --- | --- | --- |
| Bengaluru | 30.2854 | 30.2854 |
| Delhi | 30.7197 | 30.7197 |
| Hyderabad | 29.1979 | 29.1979 |
| Mumbai | 30.1085 | 30.1085 |
| Pune | 30.0204 | 30.0204 |

### 5 x 3 Mean Delivery Time Matrix by City and Weather (NumPy Verification)

| city | clear | heavy_rain | rain |
| --- | --- | --- | --- |
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

- **Maximum absolute difference between NumPy and pandas outputs**: `1.065814e-13` (asserted `< 1e-6`).

## 3. Exploratory Analysis on Training Set

### Skewness Before and After Log Transform

| Feature | Raw Skewness | Log-Transformed Skewness (ln) |
| --- | --- | --- |
| delivery_time_min | 0.7173 | -0.0892 |
| order_value_inr | 10.5778 | 0.6672 |

### Top 3 Features Most Correlated with `delivery_time_min`

| Rank | Feature | Pearson r with delivery_time_min |
| --- | --- | --- |
| 1 | distance_km | 0.7820 |
| 2 | prep_time_min | 0.3703 |
| 3 | rider_load | 0.1915 |

### Data Quality Assessment (4 Dimensions)

| Dimension | Concrete Defect Found | Affected Rows | Cleaning Step |
| --- | --- | --- | --- |
| Accuracy | Impossible orders: items = 0 and distance_km = -1.0 | 40 (25 items=0, 15 distance_km<0) | Step 4: Remove impossible values |
| Completeness | Missing distance_km, rider_load, prep_time_min plus literal 'NA' weather | 1165 numeric-missing rows (1200 cells) + 240 'NA' weather | Step 2 ('NA' -> NaN); Train-only median/mode imputation |
| Consistency | Exact duplicates; mixed date formats; city casing/spaces/'Bangalore'; 'INR x,xxx' text | 400 dupes; 2400 dd/mm/YYYY; 1438 city; 1200 INR text | Step 1 (dedup), Step 2 (city), Step 3 (value & date parsing) |
| Timeliness | Timestamps outside expected window [2026-01-01 00:00, 2026-04-30 23:59] | 0 (none found) | Verified by Step 3 parsing and post-clean assertions |

## 4. Hypothesis Tests on Imputed Training Set ($\alpha = 0.05$)

### Test 1: Normality Check & Clear vs Rain Delivery Time

- **Normality check (Shapiro-Wilk, $n = 500$ per group, seed 42)**:
  - `clear`: $W = 0.9619$, $p = 4.3140e-10$
  - `rain`: $W = 0.9763$, $p = 3.0709e-07$
  - **Test selection**: Because both samples reject normality at $\alpha = 0.05$ ($p < 0.05$, right-skewed ETA distributions), the non-parametric **Mann-Whitney U test** is used instead of an independent two-sample t-test.
- **$H_0$**: The distribution of `delivery_time_min` is identical for `clear` and `rain` weather orders (no location shift).
- **$H_1$**: The distribution of `delivery_time_min` differs between `clear` and `rain` weather orders.
- **Test statistic (Mann-Whitney U test)**: $U = 5216525.00$ (`clear` mean $= 51.52$ min, `rain` mean $= 57.47$ min)
- **p-value**: `3.2699e-65` (significance level $\alpha = 0.05$)
- **Business decision**: We reject $H_0$ ($p < 0.05$) and conclude that rain significantly increases delivery times (by ~5.9 minutes on average), so customer ETAs and rider dispatch buffers must adjust upward during rainy weather.

### Test 2: Delivery Time Across the Five Cities

- **Test selection**: Following the Shapiro-Wilk non-normality finding in Test 1, the non-parametric **Kruskal-Wallis H test** is used instead of one-way ANOVA.
- **$H_0$**: Delivery-time distributions are identical across Bengaluru, Delhi, Hyderabad, Mumbai, and Pune.
- **$H_1$**: At least one city has a different delivery-time distribution.
- **Test statistic (Kruskal-Wallis H test)**: $H = 2.9936$
- **p-value**: `5.5890e-01` (significance level $\alpha = 0.05$)
- **Business decision**: We fail to reject $H_0$ ($p = 0.5589$), indicating no statistically significant difference in delivery times across cities, meaning the platform can apply uniform city-agnostic baseline SLAs while focusing on distance, preparation time, load, and weather.

### Test 3: Independence of `payment_mode` and `cancelled`

- **$H_0$**: `payment_mode` and `cancelled` are statistically independent.
- **$H_1$**: `payment_mode` and `cancelled` are associated (not independent).
- **Test statistic (Chi-square test of independence)**: $\chi^2 = 182.2249$ (df $= 3$)
- **p-value**: `2.9172e-39` (significance level $\alpha = 0.05$)
- **Business decision**: We reject $H_0$ ($p < 0.05$), showing that cancellation rates differ significantly across payment modes (most notably higher cancellation among Cash-on-Delivery orders), which makes payment mode a valuable risk signal for operations.
- **Causality note**: A statistically significant association does not prove that a payment mode causes cancellation, because unmeasured or correlated confounders (such as basket value, customer intent, or lack of upfront payment commitment) can drive both the choice of payment mode and the likelihood of cancelling.

#### Observed Frequencies

| payment_mode | cancelled=0 | cancelled=1 |
| --- | --- | --- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

#### Expected Frequencies

| payment_mode | expected_0 | expected_1 |
| --- | --- | --- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval of Mean Delivery Time and Error Definitions

- **Sample summary (`train_imputed`, $n = 9568$)**: $\bar{x} = 53.9166$ min, $s = 14.5575$ min
- **95% Confidence Interval ($\bar{x} \pm 1.96 \cdot s / \sqrt{n}$)**: **[53.6249, 54.2083] minutes**
- **Interpretation**: If we repeated this sampling and interval-construction procedure across many independent samples of size 9568, approximately 95% of the resulting intervals would contain the true population mean delivery time.
- **Type I error (Test 1)**: Concluding that `rain` changes delivery times when in reality `clear` and `rain` weather have identical delivery-time distributions (a false alarm leading to unnecessarily padded ETAs).
- **Type II error (Test 1)**: Failing to detect a real difference between `clear` and `rain` delivery times when rain actually delays orders (a missed effect leading to under-estimated ETAs during rain).
