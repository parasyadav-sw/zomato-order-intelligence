"""Data drift checks: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

MONITORED_NUMERIC_COLS: List[str] = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

WEATHER_CATEGORIES: List[str] = ["clear", "rain", "heavy_rain", "missing"]


def classify_psi(psi: float) -> str:
    if psi < 0.1:
        return "no drift"
    if psi <= 0.2:
        return "monitor"
    return "significant drift"


def _compute_numeric_psi(ref_vals: np.ndarray, cur_vals: np.ndarray, n_bins: int = 10) -> Tuple[float, int]:
    """Compute quantile-binned PSI dropping duplicate quantile edges."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(ref_vals, quantiles)
    edges = np.unique(edges)
    if len(edges) <= 2:
        # Collapses to <= 1 bin (e.g. binary promo_used) -> PSI is 0 by definition
        return 0.0, 1

    # Extend outer edges to -inf/+inf so out-of-range shifted observations stay captured
    bin_edges = edges.copy()
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    actual_bins = len(bin_edges) - 1

    ref_counts, _ = np.histogram(ref_vals, bins=bin_edges)
    cur_counts, _ = np.histogram(cur_vals, bins=bin_edges)

    ref_shares = np.where(ref_counts == 0, 1e-4, ref_counts / len(ref_vals))
    cur_shares = np.where(cur_counts == 0, 1e-4, cur_counts / len(cur_vals))

    psi = float(np.sum((cur_shares - ref_shares) * np.log(cur_shares / ref_shares)))
    return psi, actual_bins


def _compute_weather_psi(ref_series: pd.Series, cur_series: pd.Series) -> Tuple[float, int]:
    ref_cat = ref_series.fillna("missing").astype(str)
    cur_cat = cur_series.fillna("missing").astype(str)

    ref_counts = np.array([(ref_cat == c).sum() for c in WEATHER_CATEGORIES], dtype=float)
    cur_counts = np.array([(cur_cat == c).sum() for c in WEATHER_CATEGORIES], dtype=float)

    ref_shares = np.where(ref_counts == 0, 1e-4, ref_counts / len(ref_cat))
    cur_shares = np.where(cur_counts == 0, 1e-4, cur_counts / len(cur_cat))

    psi = float(np.sum((cur_shares - ref_shares) * np.log(cur_shares / ref_shares)))
    return psi, len(WEATHER_CATEGORIES)


def compute_drift_report(
    ref_df: pd.DataFrame, cur_df: pd.DataFrame, non_model_cols: set[str] | None = None
) -> pd.DataFrame:
    """Compare cur_df against ref_df across 6 numeric inputs + 4-category weather."""
    non_model = non_model_cols if non_model_cols is not None else {"prep_time_min"}
    rows: List[Dict[str, object]] = []

    for col in MONITORED_NUMERIC_COLS:
        r_vals = ref_df[col].dropna().to_numpy(dtype=float)
        c_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = ks_2samp(r_vals, c_vals)
        psi, bins_used = _compute_numeric_psi(r_vals, c_vals, n_bins=10)
        rows.append(
            {
                "Feature": col,
                "Model Role": "not a model feature" if col in non_model else "model feature",
                "Bins": bins_used,
                "KS Stat": float(ks_stat),
                "KS p-value": float(ks_p),
                "PSI": float(psi),
                "Status": classify_psi(psi),
            }
        )

    w_psi, w_bins = _compute_weather_psi(ref_df["weather"], cur_df["weather"])
    rows.append(
        {
            "Feature": "weather",
            "Model Role": "model feature",
            "Bins": w_bins,
            "KS Stat": float("nan"),
            "KS p-value": float("nan"),
            "PSI": float(w_psi),
            "Status": classify_psi(w_psi),
        }
    )
    return pd.DataFrame(rows)


def create_shifted_test(test_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Shift test_df: distance_km += 4 and relabel non-heavy_rain weather to reach 25% heavy_rain."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    n_total = len(shifted)
    target_heavy = int(round(0.25 * n_total))
    current_heavy = int((shifted["weather"] == "heavy_rain").sum())
    need = max(0, target_heavy - current_heavy)

    eligible_idx = shifted.index[shifted["weather"].fillna("missing") != "heavy_rain"].to_numpy()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(eligible_idx, size=need, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    return shifted
