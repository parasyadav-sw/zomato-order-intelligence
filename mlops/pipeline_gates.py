"""Release gates for data quality, model performance, and prediction outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import MODEL_INPUT_COLUMNS

REPO_ROOT = Path(__file__).resolve().parent.parent


def data_quality_gate(
    df: pd.DataFrame,
    eta_pipeline,
    min_minority_share: float = 0.05,
) -> Tuple[bool, List[str]]:
    """Verify imputed nulls, exact input/preprocessed feature count, binary target, no constant feature, and minority share."""
    reasons: List[str] = []

    missing_input = [c for c in MODEL_INPUT_COLUMNS if c not in df.columns]
    if missing_input:
        reasons.append(f"Missing required input columns: {missing_input}")
        return False, reasons

    if len(MODEL_INPUT_COLUMNS) != 10:
        reasons.append(f"Expected 10 input features, got {len(MODEL_INPUT_COLUMNS)}")

    X = df[MODEL_INPUT_COLUMNS]
    # Verify zero NaNs after pipeline feature engineering + imputation
    X_feat = eta_pipeline.named_steps["features"].transform(X)
    X_prep = eta_pipeline.named_steps["preprocess"].transform(X_feat)
    if np.isnan(X_prep).any():
        reasons.append("Found NaN values after pipeline imputation.")

    if X_prep.shape[1] < 10:
        reasons.append(f"Unexpected preprocessed feature count: {X_prep.shape[1]}")

    # Constant feature check
    constant_cols = [c for c in MODEL_INPUT_COLUMNS if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        reasons.append(f"Constant feature(s) detected: {constant_cols}")

    # Binary target check
    if "cancelled" not in df.columns:
        reasons.append("Missing 'cancelled' target column.")
    else:
        uniq_targets = set(df["cancelled"].dropna().unique().tolist())
        if not uniq_targets.issubset({0, 1}) or len(uniq_targets) != 2:
            reasons.append(f"Target 'cancelled' is not binary {{0, 1}}: {uniq_targets}")
        else:
            pos_share = float((df["cancelled"] == 1).mean())
            min_share = min(pos_share, 1.0 - pos_share)
            if min_share < min_minority_share:
                reasons.append(
                    f"Minority class share {min_share:.4f} is below threshold {min_minority_share:.4f}."
                )

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"All data-quality checks passed (rows={len(df)}, input_cols={len(MODEL_INPUT_COLUMNS)}, "
            f"preprocessed_cols={X_prep.shape[1]}, minority_share={min(float((df['cancelled']==1).mean()), 1-float((df['cancelled']==1).mean())):.4f})."
        )
    return passed, reasons


def model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
) -> Tuple[bool, List[str]]:
    """Verify ETA 30% improvement over baseline, cancel PR-AUC >= 2x positive rate, and no NaN probs."""
    reasons: List[str] = []

    y_eta_tr = train_df["delivery_time_min"].to_numpy(dtype=float)
    y_eta_te = test_df["delivery_time_min"].to_numpy(dtype=float)
    baseline_rmse = float(root_mean_squared_error(y_eta_te, np.full_like(y_eta_te, y_eta_tr.mean())))
    eta_preds = eta_pipeline.predict(test_df[MODEL_INPUT_COLUMNS])
    eta_rmse = float(root_mean_squared_error(y_eta_te, eta_preds))

    if eta_rmse > 0.70 * baseline_rmse:
        reasons.append(
            f"ETA test RMSE {eta_rmse:.4f} fails >=30% reduction target ({0.70 * baseline_rmse:.4f})."
        )

    y_can_te = test_df["cancelled"].to_numpy(dtype=int)
    pos_rate = float(y_can_te.mean())
    cancel_probs = cancel_pipeline.predict_proba(test_df[MODEL_INPUT_COLUMNS])[:, 1]
    if np.isnan(cancel_probs).any():
        reasons.append("Cancel-risk predicted probabilities contain NaN.")
    else:
        pr_auc = float(average_precision_score(y_can_te, cancel_probs))
        if pr_auc < 2.0 * pos_rate:
            reasons.append(f"Cancel PR-AUC {pr_auc:.4f} is below 2x positive rate ({2.0 * pos_rate:.4f}).")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"Model gate passed (ETA RMSE={eta_rmse:.4f} vs 0.70*baseline={0.70*baseline_rmse:.4f}; "
            f"Cancel PR-AUC={average_precision_score(y_can_te, cancel_probs):.4f} vs 2*pos_rate={2*pos_rate:.4f})."
        )
    return passed, reasons


def output_gate(
    test_df: pd.DataFrame,
    eta_pipeline,
    cancel_pipeline,
    threshold: float,
) -> Tuple[bool, List[str]]:
    """Verify cancel labels are strictly {0, 1} and ETA predictions are strictly positive."""
    reasons: List[str] = []

    X_te = test_df[MODEL_INPUT_COLUMNS]
    eta_preds = eta_pipeline.predict(X_te)
    cancel_probs = cancel_pipeline.predict_proba(X_te)[:, 1]
    cancel_labels = (cancel_probs >= threshold).astype(int)

    if not (eta_preds > 0).all():
        reasons.append("ETA predictions contain non-positive values.")

    uniq_labels = set(np.unique(cancel_labels).tolist())
    if not uniq_labels.issubset({0, 1}):
        reasons.append(f"Cancel-risk labels contain invalid values outside {{0, 1}}: {uniq_labels}")

    passed = len(reasons) == 0
    if passed:
        reasons.append(
            f"Output gate passed (min ETA={eta_preds.min():.2f} > 0; cancel labels subset of {{0, 1}})."
        )
    return passed, reasons


def run_all_gates(
    corrupt_constant_col: str | None = None,
    min_minority_share: float = 0.05,
) -> bool:
    train_df = pd.read_csv(REPO_ROOT / "data" / "train.csv")
    test_df = pd.read_csv(REPO_ROOT / "data" / "test.csv")
    if corrupt_constant_col:
        train_df[corrupt_constant_col] = 1

    eta_pipe = joblib.load(REPO_ROOT / "models" / "eta_pipeline.joblib")
    cancel_pipe = joblib.load(REPO_ROOT / "models" / "cancel_pipeline.joblib")
    with open(REPO_ROOT / "models" / "cancel_threshold.json", "r", encoding="utf-8") as f:
        thr = float(json.load(f)["threshold"])

    g1_ok, g1_reasons = data_quality_gate(train_df, eta_pipe, min_minority_share=min_minority_share)
    g2_ok, g2_reasons = model_gate(train_df, test_df, eta_pipe, cancel_pipe)
    g3_ok, g3_reasons = output_gate(test_df, eta_pipe, cancel_pipe, thr)

    print(f"[Gate 1 - Data Quality] {'PASS' if g1_ok else 'FAIL'}: {'; '.join(g1_reasons)}")
    print(f"[Gate 2 - Model]        {'PASS' if g2_ok else 'FAIL'}: {'; '.join(g2_reasons)}")
    print(f"[Gate 3 - Output]       {'PASS' if g3_ok else 'FAIL'}: {'; '.join(g3_reasons)}")
    return g1_ok and g2_ok and g3_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run MLOps release gates.")
    parser.add_argument(
        "--corrupt-constant",
        default=None,
        help="Optional column name in train.csv to set to a constant value to test gate failure.",
    )
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    args = parser.parse_args()

    ok = run_all_gates(
        corrupt_constant_col=args.corrupt_constant,
        min_minority_share=args.min_minority_share,
    )
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
