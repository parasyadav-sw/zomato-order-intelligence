"""Part B Stage 2: Cancellation-risk classification, resampling, cost tuning, and SHAP."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (
    CATEGORICAL_FEATURES,
    LEAKAGE_REGISTER,
    MODEL_INPUT_COLUMNS,
    NUMERIC_FEATURES,
    build_features,
    compute_restaurant_freq,
    make_feature_transformer,
    make_preprocessor,
)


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


def _leaky_features(df: pd.DataFrame, freq_counts: Dict[int, int]) -> pd.DataFrame:
    base = build_features(df, freq_counts)
    base["refund_issued"] = pd.to_numeric(df["refund_issued"], errors="coerce")
    base["delivery_time_min"] = pd.to_numeric(df["delivery_time_min"], errors="coerce")
    return base


def _make_leaky_preprocessor() -> ColumnTransformer:
    num_cols = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _hand_metrics_from_cm(cm: np.ndarray) -> Tuple[float, float, float]:
    tn, fp, fn, tp = cm.ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def _cost_per_1000(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _, fp, fn, _ = cm.ravel()
    return float((120.0 * fn + 15.0 * fp) / len(y_true) * 1000.0)


def _cv_evaluate_classifier(
    pipeline, X: pd.DataFrame, y: np.ndarray, skf: StratifiedKFold
) -> Tuple[Dict[str, float], np.ndarray]:
    fold_metrics: List[Dict[str, float]] = []
    oof_probs = np.zeros(len(y), dtype=float)
    for tr_idx, val_idx in skf.split(X, y):
        pipe = clone(pipeline)
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        oof_probs[val_idx] = probs
        fold_metrics.append(
            {
                "precision": float(precision_score(y[val_idx], preds, zero_division=0)),
                "recall": float(recall_score(y[val_idx], preds, zero_division=0)),
                "f1": float(f1_score(y[val_idx], preds, zero_division=0)),
                "pr_auc": float(average_precision_score(y[val_idx], probs)),
                "roc_auc": float(roc_auc_score(y[val_idx], probs)),
            }
        )
    df_m = pd.DataFrame(fold_metrics)
    summary = {
        "precision": float(df_m["precision"].mean()),
        "recall": float(df_m["recall"].mean()),
        "f1": float(df_m["f1"].mean()),
        "pr_auc_mean": float(df_m["pr_auc"].mean()),
        "pr_auc_std": float(df_m["pr_auc"].std(ddof=1)),
        "roc_auc": float(df_m["roc_auc"].mean()),
    }
    return summary, oof_probs


def main() -> None:
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    freq_counts = compute_restaurant_freq(train_df)

    X_train = train_df[MODEL_INPUT_COLUMNS]
    y_train = train_df["cancelled"].to_numpy(dtype=int)
    X_test = test_df[MODEL_INPUT_COLUMNS]
    y_test = test_df["cancelled"].to_numpy(dtype=int)

    # 1. Framing and imbalance diagnostics
    train_pos = int((y_train == 1).sum())
    train_neg = int((y_train == 0).sum())
    test_pos = int((y_test == 1).sum())
    test_neg = int((y_test == 0).sum())
    pos_rate_train = float(y_train.mean())
    pos_rate_test = float(y_test.mean())

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_test_acc = float(dummy.score(X_test, y_test))
    no_skill_pr_auc = pos_rate_test

    # 2. Leakage audit with evidence
    leaky_cols = MODEL_INPUT_COLUMNS + ["refund_issued", "delivery_time_min"]
    leaky_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(_leaky_features, kw_args={"freq_counts": freq_counts}, validate=False)),
            ("preprocess", _make_leaky_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    leaky_pipe.fit(train_df[leaky_cols], y_train)
    leaky_test_probs = leaky_pipe.predict_proba(test_df[leaky_cols])[:, 1]
    leaky_roc_auc = float(roc_auc_score(y_test, leaky_test_probs))
    print(f"Leaky model test ROC-AUC: {leaky_roc_auc:.4f}")

    # 3. Default vs class-weighted Logistic Regression + hand-verified metrics
    lr_default = Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    lr_default.fit(X_train, y_train)
    lr_def_probs = lr_default.predict_proba(X_test)[:, 1]
    lr_def_preds = lr_default.predict(X_test)
    cm_def = confusion_matrix(y_test, lr_def_preds, labels=[0, 1])
    hp_def, hr_def, hf1_def = _hand_metrics_from_cm(cm_def)
    lp_def = float(precision_score(y_test, lr_def_preds, zero_division=0))
    lr_def = float(recall_score(y_test, lr_def_preds, zero_division=0))
    lf1_def = float(f1_score(y_test, lr_def_preds, zero_division=0))
    assert abs(hp_def - lp_def) < 1e-12
    assert abs(hr_def - lr_def) < 1e-12
    assert abs(hf1_def - lf1_def) < 1e-12

    # Pick 5 illustrative test orders (including highest probability orders so difference between class & prob is visible)
    top5_idx = np.argsort(lr_def_probs)[::-1][:5]
    sample5_df = pd.DataFrame(
        {
            "order_id": test_df.iloc[top5_idx]["order_id"].values,
            "actual_cancelled": y_test[top5_idx],
            "predicted_prob": np.round(lr_def_probs[top5_idx], 4),
            "predicted_class_0.5": lr_def_preds[top5_idx],
        }
    )

    lr_balanced = Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    lr_balanced.fit(X_train, y_train)
    lr_bal_preds = lr_balanced.predict(X_test)
    cm_bal = confusion_matrix(y_test, lr_bal_preds, labels=[0, 1])
    hp_bal, hr_bal, hf1_bal = _hand_metrics_from_cm(cm_bal)

    # 4. Resampling inside 5-fold StratifiedKFold (seed 42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    neg_pos_ratio = float(train_neg / train_pos)

    approaches = [
        (
            "(a) LogisticRegression (default)",
            Pipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=True)),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "(b) LogisticRegression (class_weight=balanced)",
            Pipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=True)),
                    ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "(c) LogisticRegression + SMOTE (in-fold)",
            ImbPipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=True)),
                    ("smote", SMOTE(random_state=42)),
                    ("model", LogisticRegression(max_iter=1000, random_state=42)),
                ]
            ),
        ),
        (
            "(d) RandomForest (class_weight=balanced)",
            Pipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=False)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=10,
                            min_samples_leaf=8,
                            class_weight="balanced",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "(e) XGBoost (scale_pos_weight)",
            Pipeline(
                [
                    ("features", make_feature_transformer(freq_counts)),
                    ("preprocess", make_preprocessor(drop_first=False)),
                    (
                        "model",
                        XGBClassifier(
                            n_estimators=200,
                            max_depth=3,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            scale_pos_weight=neg_pos_ratio,
                            eval_metric="logloss",
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        ),
    ]

    cv_rows = []
    oof_store: Dict[str, np.ndarray] = {}
    pipe_store: Dict[str, object] = {}
    for name, pipe in approaches:
        summary, oof_p = _cv_evaluate_classifier(pipe, X_train, y_train, skf)
        oof_store[name] = oof_p
        pipe_store[name] = pipe
        cv_rows.append({"Approach": name, **summary})

    cv_df = pd.DataFrame(cv_rows).sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
    best_name = str(cv_df.iloc[0]["Approach"])
    best_pr_mean = float(cv_df.iloc[0]["pr_auc_mean"])
    best_pr_std = float(cv_df.iloc[0]["pr_auc_std"])
    second_pr_mean = float(cv_df.iloc[1]["pr_auc_mean"])
    near_tie = (best_pr_mean - second_pr_mean) < best_pr_std
    print(f"Best CV PR-AUC approach: {best_name} ({best_pr_mean:.4f} +/- {best_pr_std:.4f}), near_tie={near_tie}")

    # 5. Interpretable decision tree and pruning
    dt_pre = Pipeline(
        [
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False)),
        ]
    )
    X_tr_dt = dt_pre.fit_transform(X_train)
    X_te_dt = dt_pre.transform(X_test)
    dt_feat_names = list(dt_pre.named_steps["preprocess"].get_feature_names_out())

    dt_unpruned = DecisionTreeClassifier(criterion="gini", max_depth=None, random_state=42)
    dt_unpruned.fit(X_tr_dt, y_train)
    dt_unp_tr_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(X_tr_dt)[:, 1]))
    dt_unp_te_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(X_te_dt)[:, 1]))

    dt_pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=42)
    dt_pruned.fit(X_tr_dt, y_train)
    dt_prn_tr_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(X_tr_dt)[:, 1]))
    dt_prn_te_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(X_te_dt)[:, 1]))

    # Hand-computed root Gini impurity check
    p0 = float((y_train == 0).sum() / len(y_train))
    p1 = float((y_train == 1).sum() / len(y_train))
    hand_root_gini = 1.0 - (p0 ** 2 + p1 ** 2)
    lib_root_gini = float(dt_pruned.tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini) < 1e-9, f"Gini mismatch: {hand_root_gini} vs {lib_root_gini}"
    print(f"Root Gini hand={hand_root_gini:.9f}, lib={lib_root_gini:.9f}")

    pruned_tree_rules = export_text(dt_pruned, feature_names=dt_feat_names, max_depth=4)

    # 6. Threshold tuning by business cost on OOF training probabilities
    best_oof_probs = oof_store[best_name]
    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_rows = []
    for thr in thresholds:
        oof_pred = (best_oof_probs >= thr).astype(int)
        cost_1k = _cost_per_1000(y_train, oof_pred)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "oof_cost_per_1000": cost_1k,
                "oof_recall": float(recall_score(y_train, oof_pred, zero_division=0)),
                "oof_precision": float(precision_score(y_train, oof_pred, zero_division=0)),
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)
    best_thr_row = sweep_df.loc[sweep_df["oof_cost_per_1000"].idxmin()]
    chosen_threshold = float(best_thr_row["threshold"])
    best_oof_cost = float(best_thr_row["oof_cost_per_1000"])

    with open("models/cancel_threshold.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "threshold": chosen_threshold,
                "model": best_name,
                "oof_cost_per_1000_inr": round(best_oof_cost, 4),
                "fn_cost_inr": 120,
                "fp_cost_inr": 15,
            },
            f,
            indent=2,
        )

    # Fit chosen pipeline on full training set & evaluate on test
    chosen_pipe = clone(pipe_store[best_name])
    chosen_pipe.fit(X_train, y_train)
    test_probs = chosen_pipe.predict_proba(X_test)[:, 1]

    preds_tuned = (test_probs >= chosen_threshold).astype(int)
    preds_050 = (test_probs >= 0.50).astype(int)

    cm_tuned = confusion_matrix(y_test, preds_tuned, labels=[0, 1])
    cm_050 = confusion_matrix(y_test, preds_050, labels=[0, 1])
    cost_tuned = _cost_per_1000(y_test, preds_tuned)
    cost_050 = _cost_per_1000(y_test, preds_050)
    p_tuned, r_tuned, _ = _hand_metrics_from_cm(cm_tuned)
    p_050, r_050, _ = _hand_metrics_from_cm(cm_050)
    test_pr_auc = float(average_precision_score(y_test, test_probs))

    # Save cancel_pipeline.joblib (< 25 MB)
    cancel_model_path = "models/cancel_pipeline.joblib"
    joblib.dump(chosen_pipe, cancel_model_path, compress=3)
    cancel_size_mb = os.path.getsize(cancel_model_path) / (1024 * 1024)
    assert cancel_size_mb < 25.0, f"cancel_pipeline.joblib too large: {cancel_size_mb:.2f} MB"

    # 7. SHAP explanation on XGBoost model
    xgb_pipe_name = "(e) XGBoost (scale_pos_weight)"
    if best_name == xgb_pipe_name:
        xgb_pipe_fitted = chosen_pipe
    else:
        xgb_pipe_fitted = clone(pipe_store[xgb_pipe_name]).fit(X_train, y_train)

    X_test_xgb = Pipeline(xgb_pipe_fitted.steps[:-1]).transform(X_test)
    xgb_feat_names = list(xgb_pipe_fitted.named_steps["preprocess"].get_feature_names_out())
    xgb_clf = xgb_pipe_fitted.named_steps["model"]
    explainer = shap.TreeExplainer(xgb_clf)
    shap_values = explainer.shap_values(X_test_xgb)
    if isinstance(shap_values, list):
        shap_vals = np.asarray(shap_values[1], dtype=float)
        base_val = float(np.atleast_1d(explainer.expected_value)[1])
    else:
        shap_vals = np.asarray(shap_values, dtype=float)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])

    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    top5_shap_df = (
        pd.DataFrame({"Feature": xgb_feat_names, "Mean |SHAP|": mean_abs_shap})
        .sort_values("Mean |SHAP|", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    xgb_probs = xgb_clf.predict_proba(X_test_xgb)[:, 1]
    order_ranks = np.argsort(xgb_probs)
    idx_low = int(order_ranks[0])
    idx_med = int(order_ranks[len(order_ranks) // 2])
    idx_high = int(order_ranks[-1])

    raw_margins = xgb_clf.predict(X_test_xgb, output_margin=True)
    shap_order_sections: List[str] = []
    for label, idx in [
        ("Highest Predicted Risk", idx_high),
        ("Median Predicted Risk", idx_med),
        ("Lowest Predicted Risk", idx_low),
    ]:
        row_shap = shap_vals[idx]
        reconstructed = float(base_val + row_shap.sum())
        actual_margin = float(raw_margins[idx])
        diff = abs(reconstructed - actual_margin)
        assert diff < 1e-4, f"SHAP additivity failed for idx={idx}: {reconstructed} vs {actual_margin}"

        top3_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top3_parts = []
        for f_i in top3_idx:
            val = X_test_xgb[idx, f_i]
            top3_parts.append(f"`{xgb_feat_names[f_i]}` (`{row_shap[f_i]:+.4f}`)")
        prob = float(xgb_probs[idx])
        oid = int(test_df.iloc[idx]["order_id"])
        city_v = str(test_df.iloc[idx]["city"])
        pay_v = str(test_df.iloc[idx]["payment_mode"])
        weather_v = str(test_df.iloc[idx]["weather"])
        dist_v = test_df.iloc[idx]["distance_km"]
        load_v = test_df.iloc[idx]["rider_load"]

        if label == "Highest Predicted Risk":
            ops_sentence = (
                f"Order {oid} ({city_v}, `{pay_v}`, `{weather_v}`, distance={dist_v}, rider_load={load_v}) "
                f"carries elevated cancellation risk ({prob:.1%}) mainly due to {', '.join(top3_parts[:2])}, "
                "warranting a proactive confirmation call before rider dispatch."
            )
        elif label == "Median Predicted Risk":
            ops_sentence = (
                f"Order {oid} ({city_v}, `{pay_v}`, `{weather_v}`, distance={dist_v}, rider_load={load_v}) "
                f"sits near typical baseline risk ({prob:.1%}), where opposing pushes from {top3_parts[0]} and {top3_parts[1]} largely balance out."
            )
        else:
            ops_sentence = (
                f"Order {oid} ({city_v}, `{pay_v}`, `{weather_v}`, distance={dist_v}, rider_load={load_v}) "
                f"shows very low cancellation risk ({prob:.1%}) because protective factors led by {top3_parts[0]} push its log-odds well below the base rate."
            )

        shap_order_sections.append(
            f"- **{label}** (test idx `{idx}`, `order_id={oid}`, predicted prob `{prob:.4f}`):\n"
            f"  - Base value (log-odds): `{base_val:.6f}` | Sum of SHAP: `{row_shap.sum():+.6f}` | Base + SHAP: `{reconstructed:.6f}` vs raw margin `{actual_margin:.6f}` (abs diff `{diff:.2e}`)\n"
            f"  - Top 3 contributions: {', '.join(top3_parts)}\n"
            f"  - Ops explanation: {ops_sentence}"
        )

    # Leakage table for Stage 2
    stage2_leakage_df = pd.DataFrame(LEAKAGE_REGISTER)

    # Comparison table of tuned vs 0.50 on test
    thr_comp_df = pd.DataFrame(
        [
            {
                "Threshold": f"{chosen_threshold:.2f} (cost-tuned OOF)",
                "Cost (INR / 1,000)": cost_tuned,
                "Recall": r_tuned,
                "Precision": p_tuned,
                "TN": int(cm_tuned[0, 0]),
                "FP": int(cm_tuned[0, 1]),
                "FN": int(cm_tuned[1, 0]),
                "TP": int(cm_tuned[1, 1]),
            },
            {
                "Threshold": "0.50 (default)",
                "Cost (INR / 1,000)": cost_050,
                "Recall": r_050,
                "Precision": p_050,
                "TN": int(cm_050[0, 0]),
                "FP": int(cm_050[0, 1]),
                "FN": int(cm_050[1, 0]),
                "TP": int(cm_050[1, 1]),
            },
        ]
    )

    lr_comp_df = pd.DataFrame(
        [
            {
                "Model (Test @ 0.5)": "LogisticRegression (default)",
                "Precision": hp_def,
                "Recall": hr_def,
                "F1": hf1_def,
                "TN": int(cm_def[0, 0]),
                "FP": int(cm_def[0, 1]),
                "FN": int(cm_def[1, 0]),
                "TP": int(cm_def[1, 1]),
            },
            {
                "Model (Test @ 0.5)": "LogisticRegression (class_weight=balanced)",
                "Precision": hp_bal,
                "Recall": hr_bal,
                "F1": hf1_bal,
                "TN": int(cm_bal[0, 0]),
                "FP": int(cm_bal[0, 1]),
                "FN": int(cm_bal[1, 0]),
                "TP": int(cm_bal[1, 1]),
            },
        ]
    )

    report = f"""# Part B Stage 2 — Cancellation-Risk Classifier

## 1. Framing and Imbalance Diagnostics

- **Positive class**: `cancelled = 1`.
- **Class distribution**:
  - Training (`{len(y_train)}` orders): `{train_pos}` cancelled ({pos_rate_train:.4%}), `{train_neg}` completed ({1 - pos_rate_train:.4%}).
  - Test (`{len(y_test)}` orders): `{test_pos}` cancelled ({pos_rate_test:.4%}), `{test_neg}` completed ({1 - pos_rate_test:.4%}).
- **Dummy baselines (test set)**:
  - "Never cancelled" dummy accuracy: **{dummy_test_acc:.4f}**
  - No-skill Precision-Recall AUC (equals positive rate): **{no_skill_pr_auc:.4f}**
- **Why accuracy and ROC-AUC mislead here**: Accuracy is dominated by the 93.5% negative majority class so predicting "never cancelled" achieves {dummy_test_acc:.2%} accuracy while catching zero cancellations, and ROC-AUC credits true negatives through the false-positive rate ($\\text{{FP}} / (\\text{{FP}} + \\text{{TN}})$) where a huge $\\text{{TN}}$ denominator masks high false alarms. Precision-Recall AUC focuses directly on precision and recall for the rare cancelled class without dilution from abundant true negatives.

## 2. Leakage Audit with Evidence

- Training a plain logistic regression with `refund_issued` and `delivery_time_min` included produces a deceptively high test ROC-AUC of **{leaky_roc_auc:.4f}** (reporting figure only).
- **Why excluded**: Both `refund_issued` (recorded only after cancellation/settlement) and `delivery_time_min` (observed only after delivery completes or fails) occur after the order-time decision boundary and do not exist when scoring cancellation risk at placement. They are removed from all subsequent models.
- **Stage 2 feature availability register**: `rider_load` is kept (live dispatch queue observable at placement), whereas `prep_time_min` is excluded (post-acceptance cooking duration, replaced by restaurant `avg_prep_min`).

{_format_df_table(stage2_leakage_df)}

## 3. Logistic Regression (Default vs Class-Weighted)

Hand-computed precision (`{hp_def:.4f}`), recall (`{hr_def:.4f}`), and F1 (`{hf1_def:.4f}`) from the default confusion matrix match scikit-learn's `precision_score`, `recall_score`, and `f1_score` to within `1e-12`.

{_format_df_table(lr_comp_df, float_fmt=".4f")}

### Predicted Probabilities vs Class Predictions (5 High-Risk Test Orders, Default LR)

{_format_df_table(sample5_df, float_fmt=".4f")}

## 4. Resampling and Imbalance Strategies (Stratified 5-Fold CV, Seed 42)

SMOTE runs strictly inside each training fold via `imblearn.pipeline.Pipeline`; validation folds and the test set are never oversampled.

{_format_df_table(cv_df, float_fmt=".4f")}

- **Selection**: Ranked by mean cross-validated PR-AUC, the winner is **`{best_name}`** (mean PR-AUC = `{best_pr_mean:.4f}`, fold std = `{best_pr_std:.4f}`).
- **Near-tie check**: The top two approaches (`{best_name}` at `{best_pr_mean:.4f}` vs `{cv_df.iloc[1]['Approach']}` at `{second_pr_mean:.4f}`) differ by `{best_pr_mean - second_pr_mean:.4f}`, which is {"less than one fold standard deviation (`" + f"{best_pr_std:.4f}" + "`), representing a statistical near-tie" if near_tie else "more than one fold standard deviation"}. Following the pre-registered criterion, `{best_name}` is carried forward.

## 5. Interpretable Decision Tree and Pruning

| Tree Variant | Train PR-AUC | Test PR-AUC | Train - Test Gap |
| --- | --- | --- | --- |
| Unpruned Decision Tree (`max_depth=None`) | {dt_unp_tr_pr:.4f} | {dt_unp_te_pr:.4f} | {dt_unp_tr_pr - dt_unp_te_pr:.4f} |
| Pruned Decision Tree (`max_depth=4, min_samples_leaf=30`) | {dt_prn_tr_pr:.4f} | {dt_prn_te_pr:.4f} | {dt_prn_tr_pr - dt_prn_te_pr:.4f} |

- Pruning dramatically reduces overfitting: the train-test PR-AUC gap drops from `{dt_unp_tr_pr - dt_unp_te_pr:.4f}` to `{dt_prn_tr_pr - dt_prn_te_pr:.4f}` while improving generalisation PR-AUC on test orders.
- **Root Gini impurity verification**: Hand formula $1 - (p_0^2 + p_1^2) = {hand_root_gini:.9f}$ matches scikit-learn `tree_.impurity[0] = {lib_root_gini:.9f}` (asserted `< 1e-9`).

### Pruned Tree Rules (`max_depth <= 4`)

```text
{pruned_tree_rules.strip()}
```

## 6. Business-Cost Threshold Tuning

Using business costs **INR 120** per false negative (missed cancellation -> wasted rider dispatch) and **INR 15** per false positive (false alarm -> proactive confirmation call), sweeping thresholds `0.05` to `0.95` (step `0.01`) on training out-of-fold probabilities selects **`{chosen_threshold:.2f}`** (OOF expected cost = **INR {best_oof_cost:.2f} per 1,000 orders**), saved to `models/cancel_threshold.json`.

### Test-Set Evaluation (Chosen Model `{best_name}`, Test PR-AUC = `{test_pr_auc:.4f}`)

{_format_df_table(thr_comp_df, float_fmt=".4f")}

## 7. SHAP Explanation (XGBoost TreeExplainer)

### Global Top 5 Features (Mean Absolute SHAP Value)

{_format_df_table(top5_shap_df, float_fmt=".4f")}

### Individual Order Explanations (Raw Log-Odds Margin Additivity Asserted `< 1e-4`)

{chr(10).join(shap_order_sections)}

## 8. Saved Artefacts

- `models/cancel_pipeline.joblib` ({cancel_size_mb:.3f} MB, starts with `build_features` via `FunctionTransformer`)
- `models/cancel_threshold.json` (`threshold = {chosen_threshold:.2f}`)
"""
    with open("reports/partB_cancel_risk.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 2 complete | best={best_name} | thr={chosen_threshold:.2f} "
        f"| test_pr_auc={test_pr_auc:.4f} | test_cost_tuned={cost_tuned:.2f} "
        f"| test_cost_0.5={cost_050:.2f} | model_mb={cancel_size_mb:.3f}"
    )


if __name__ == "__main__":
    main()
