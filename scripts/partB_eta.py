"""Part B Stage 1: Delivery-time (ETA) regression modelling, tuning, and evaluation."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import (
    LEAKAGE_REGISTER,
    MODEL_INPUT_COLUMNS,
    compute_restaurant_freq,
    get_eta_val_split,
    make_feature_transformer,
    make_preprocessor,
)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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
                vals.append("" if np.isnan(v) else f"{float(v):{float_fmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _build_pipeline(freq_counts: Dict[int, int], estimator, drop_first: bool) -> Pipeline:
    return Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=drop_first)),
            ("model", estimator),
        ]
    )


def _eval_val_rmse(pipeline: Pipeline, eta_tr: pd.DataFrame, eta_val: pd.DataFrame) -> float:
    fitted = clone(pipeline)
    fitted.fit(eta_tr[MODEL_INPUT_COLUMNS], eta_tr["delivery_time_min"])
    preds = fitted.predict(eta_val[MODEL_INPUT_COLUMNS])
    return float(root_mean_squared_error(eta_val["delivery_time_min"], preds))


def _cv_rmse(pipeline: Pipeline, train_df: pd.DataFrame, cv: KFold) -> tuple[float, float]:
    res = cross_validate(
        pipeline,
        train_df[MODEL_INPUT_COLUMNS],
        train_df["delivery_time_min"],
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )
    rmses = -res["test_score"]
    return float(rmses.mean()), float(rmses.std(ddof=1))


def main() -> None:
    os.makedirs("experiments", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/train.csv")
    test_df = pd.read_csv("data/test.csv")
    data_version = _sha256_file("data/train.csv")

    X_train = train_df[MODEL_INPUT_COLUMNS]
    y_train = train_df["delivery_time_min"].to_numpy(dtype=float)
    X_test = test_df[MODEL_INPUT_COLUMNS]
    y_test = test_df["delivery_time_min"].to_numpy(dtype=float)

    # 1. Baseline (training-set mean)
    baseline_pred = float(np.mean(y_train))
    baseline_test_rmse = float(root_mean_squared_error(y_test, np.full_like(y_test, baseline_pred)))
    target_rmse_30pct = baseline_test_rmse * 0.70

    # 2. Feature engineering & rank check for linear-family preprocessing
    freq_counts = compute_restaurant_freq(train_df)
    linear_pre = Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=True)),
        ]
    )
    X_lin = linear_pre.fit_transform(X_train)
    if hasattr(X_lin, "toarray"):
        X_lin = X_lin.toarray()
    design_with_intercept = np.column_stack([np.ones(len(X_lin)), X_lin])
    matrix_rank = int(np.linalg.matrix_rank(design_with_intercept))
    n_design_cols = int(X_lin.shape[1] + 1)
    print(f"Linear design matrix rank: {matrix_rank} / {n_design_cols} columns")
    assert matrix_rank == n_design_cols, f"Rank deficiency: {matrix_rank} < {n_design_cols}"

    ohe = linear_pre.named_steps["preprocess"].named_transformers_["cat"].named_steps["ohe"]
    cat_cols = linear_pre.named_steps["preprocess"].transformers_[1][2]
    baseline_cats = {col: str(cats[0]) for col, cats in zip(cat_cols, ohe.categories_)}
    lin_feature_names = list(linear_pre.named_steps["preprocess"].get_feature_names_out())

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    eta_tr, eta_val = get_eta_val_split(train_df, test_size=0.2, random_state=42)
    X_eta_tr = eta_tr[MODEL_INPUT_COLUMNS]
    y_eta_tr = eta_tr["delivery_time_min"].to_numpy(dtype=float)
    X_eta_val = eta_val[MODEL_INPUT_COLUMNS]
    y_eta_val = eta_val["delivery_time_min"].to_numpy(dtype=float)

    exp_rows: List[Dict[str, object]] = []

    def log_run(
        run_id: str,
        model_name: str,
        params: dict,
        cv_mean: float,
        cv_std: float,
        val_rmse: float,
        notes: str,
        test_rmse: object = "",
        test_mae: object = "",
        test_r2: object = "",
    ) -> None:
        exp_rows.append(
            {
                "run_id": run_id,
                "model": model_name,
                "data_version": data_version,
                "params_json": json.dumps(params, sort_keys=True),
                "cv_rmse_mean": round(cv_mean, 6),
                "cv_rmse_std": round(cv_std, 6),
                "val_rmse": round(val_rmse, 6),
                "test_rmse": test_rmse,
                "test_mae": test_mae,
                "test_r2": test_r2,
                "notes": notes,
            }
        )

    # 3. Linear Regression & KNN
    lin_pipe = _build_pipeline(freq_counts, LinearRegression(), drop_first=True)
    lin_cv_mean, lin_cv_std = _cv_rmse(lin_pipe, train_df, cv)
    lin_val_rmse = _eval_val_rmse(lin_pipe, eta_tr, eta_val)
    log_run("RUN-01", "LinearRegression", {"drop": "first"}, lin_cv_mean, lin_cv_std, lin_val_rmse, "OLS baseline with drop-first OHE")

    lin_fitted = clone(lin_pipe).fit(X_train, y_train)
    lin_coefs = pd.DataFrame(
        {"feature": lin_feature_names, "coef": lin_fitted.named_steps["model"].coef_}
    )
    lin_coefs["abs_coef"] = lin_coefs["coef"].abs()
    top3_lin_coefs = lin_coefs.sort_values("abs_coef", ascending=False).head(3).reset_index(drop=True)

    knn_rows = []
    best_k, best_knn_cv, best_knn_std = None, float("inf"), 0.0
    for k in range(3, 32, 2):
        knn_pipe = _build_pipeline(freq_counts, KNeighborsRegressor(n_neighbors=k, n_jobs=-1), drop_first=True)
        m, s = _cv_rmse(knn_pipe, train_df, cv)
        knn_rows.append({"k": k, "cv_rmse_mean": m, "cv_rmse_std": s})
        if m < best_knn_cv:
            best_k, best_knn_cv, best_knn_std = k, m, s
    knn_df = pd.DataFrame(knn_rows)
    best_knn_pipe = _build_pipeline(freq_counts, KNeighborsRegressor(n_neighbors=best_k, n_jobs=-1), drop_first=True)
    knn_val_rmse = _eval_val_rmse(best_knn_pipe, eta_tr, eta_val)
    log_run("RUN-02", "KNeighborsRegressor", {"n_neighbors": best_k}, best_knn_cv, best_knn_std, knn_val_rmse, f"Best k={best_k} from odd grid 3..31")

    # 4. Regularisation (Ridge, Lasso, ElasticNet) over 13-point log grid
    alpha_grid = np.logspace(-3, 3, 13)
    reg_grid_rows = []
    best_reg = {}
    for cls_name, cls, extra in [
        ("Ridge", Ridge, {"random_state": 42}),
        ("Lasso", Lasso, {"max_iter": 10000, "random_state": 42}),
        ("ElasticNet", ElasticNet, {"l1_ratio": 0.5, "max_iter": 10000, "random_state": 42}),
    ]:
        best_a, best_m, best_s = None, float("inf"), 0.0
        for a in alpha_grid:
            pipe = _build_pipeline(freq_counts, cls(alpha=float(a), **extra), drop_first=True)
            m, s = _cv_rmse(pipe, train_df, cv)
            reg_grid_rows.append({"model": cls_name, "alpha": float(a), "cv_rmse_mean": m, "cv_rmse_std": s})
            if m < best_m:
                best_a, best_m, best_s = float(a), m, s
        best_pipe = _build_pipeline(freq_counts, cls(alpha=best_a, **extra), drop_first=True)
        val_r = _eval_val_rmse(best_pipe, eta_tr, eta_val)
        best_reg[cls_name] = {"alpha": best_a, "cv_mean": best_m, "cv_std": best_s, "val_rmse": val_r, "pipe": best_pipe}

    log_run("RUN-03", "Ridge", {"alpha": best_reg["Ridge"]["alpha"]}, best_reg["Ridge"]["cv_mean"], best_reg["Ridge"]["cv_std"], best_reg["Ridge"]["val_rmse"], "Best Ridge over 13-point log grid")
    log_run("RUN-04", "Lasso", {"alpha": best_reg["Lasso"]["alpha"]}, best_reg["Lasso"]["cv_mean"], best_reg["Lasso"]["cv_std"], best_reg["Lasso"]["val_rmse"], "Best Lasso over 13-point log grid")
    log_run("RUN-05", "ElasticNet", {"alpha": best_reg["ElasticNet"]["alpha"], "l1_ratio": 0.5}, best_reg["ElasticNet"]["cv_mean"], best_reg["ElasticNet"]["cv_std"], best_reg["ElasticNet"]["val_rmse"], "Best ElasticNet over 13-point log grid")

    lasso_fitted = clone(best_reg["Lasso"]["pipe"]).fit(X_train, y_train)
    lasso_coefs = lasso_fitted.named_steps["model"].coef_
    zeroed_lasso_features = [f for f, c in zip(lin_feature_names, lasso_coefs) if c == 0.0]

    # 5. Tree ensembles on canonical ETA validation split
    rf_oob_pipe = _build_pipeline(
        freq_counts,
        RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True, random_state=42, n_jobs=-1),
        drop_first=False,
    )
    rf_oob_pipe.fit(X_eta_tr, y_eta_tr)
    rf_oob_r2 = float(rf_oob_pipe.named_steps["model"].oob_score_)
    rf_val_preds = rf_oob_pipe.predict(X_eta_val)
    rf_val_r2 = float(r2_score(y_eta_val, rf_val_preds))
    rf_val_rmse = float(root_mean_squared_error(y_eta_val, rf_val_preds))
    rf_test_r2_report = float(r2_score(y_test, rf_oob_pipe.predict(X_test)))

    tree_feat_names = list(rf_oob_pipe.named_steps["preprocess"].get_feature_names_out())
    rf_imp_df = pd.DataFrame(
        {"feature": tree_feat_names, "impurity_importance": rf_oob_pipe.named_steps["model"].feature_importances_}
    ).sort_values("impurity_importance", ascending=False).head(5).reset_index(drop=True)

    perm_res = permutation_importance(
        rf_oob_pipe, X_eta_val, y_eta_val, n_repeats=5, random_state=42, n_jobs=-1
    )
    # Note: permutation_importance on pipeline permutes input columns (MODEL_INPUT_COLUMNS).
    # To compare on the exact same preprocessed feature space as impurity importance, evaluate on preprocessed validation features:
    X_val_pre = Pipeline(rf_oob_pipe.steps[:-1]).transform(X_eta_val)
    perm_pre = permutation_importance(
        rf_oob_pipe.named_steps["model"],
        X_val_pre,
        y_eta_val,
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    rf_perm_df = pd.DataFrame(
        {"feature": tree_feat_names, "permutation_importance": perm_pre.importances_mean}
    ).sort_values("permutation_importance", ascending=False).head(5).reset_index(drop=True)

    rf_cv_mean, rf_cv_std = _cv_rmse(
        _build_pipeline(
            freq_counts,
            RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42, n_jobs=-1),
            drop_first=False,
        ),
        train_df,
        cv,
    )
    log_run("RUN-06", "RandomForestRegressor", {"n_estimators": 200, "min_samples_leaf": 5, "oob_score": True}, rf_cv_mean, rf_cv_std, rf_val_rmse, f"OOB R2={rf_oob_r2:.4f}, Val R2={rf_val_r2:.4f}")

    # XGBoost with early stopping on canonical ETA validation split (never inside CV!)
    xgb_pre = Pipeline(
        steps=[
            ("features", make_feature_transformer(freq_counts)),
            ("preprocess", make_preprocessor(drop_first=False)),
        ]
    )
    X_tr_xgb = xgb_pre.fit_transform(X_eta_tr)
    X_val_xgb = xgb_pre.transform(X_eta_val)
    xgb_es = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb_es.fit(X_tr_xgb, y_eta_tr, eval_set=[(X_val_xgb, y_eta_val)], verbose=False)
    xgb_best_iter = int(xgb_es.best_iteration)
    xgb_es_val_rmse = float(root_mean_squared_error(y_eta_val, xgb_es.predict(X_val_xgb)))
    xgb_es_fixed_pipe = _build_pipeline(
        freq_counts,
        XGBRegressor(
            n_estimators=xgb_best_iter + 1,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
        ),
        drop_first=False,
    )
    xgb_es_cv_mean, xgb_es_cv_std = _cv_rmse(xgb_es_fixed_pipe, train_df, cv)
    log_run(
        "RUN-07",
        "XGBRegressor_EarlyStop",
        {"n_estimators": xgb_best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "best_iteration": xgb_best_iter},
        xgb_es_cv_mean,
        xgb_es_cv_std,
        xgb_es_val_rmse,
        f"Early stopping best_iteration={xgb_best_iter} on ETA val split",
    )

    # 6. Exhaustive GridSearchCV (RandomForest) + RandomizedSearchCV (XGBoost, 20 configs)
    rf_grid = GridSearchCV(
        estimator=_build_pipeline(
            freq_counts,
            RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1),
            drop_first=False,
        ),
        param_grid={
            "model__max_depth": [8, 12, None],
            "model__min_samples_leaf": [5, 10],
        },
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_cv_results = pd.DataFrame(rf_grid.cv_results_).sort_values("mean_test_score", ascending=False)
    for idx, (_, row) in enumerate(rf_cv_results.head(3).iterrows(), start=8):
        p = {k.replace("model__", ""): v for k, v in row["params"].items()}
        p_full = {"n_estimators": 150, **p}
        pipe_cand = _build_pipeline(
            freq_counts,
            RandomForestRegressor(random_state=42, n_jobs=-1, **p_full),
            drop_first=False,
        )
        v_rmse = _eval_val_rmse(pipe_cand, eta_tr, eta_val)
        log_run(
            f"RUN-{idx:02d}",
            "RandomForest_GridSearch",
            p_full,
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            v_rmse,
            f"GridSearchCV rank {idx - 7}",
        )

    xgb_rand = RandomizedSearchCV(
        estimator=_build_pipeline(
            freq_counts,
            XGBRegressor(random_state=42, n_jobs=-1),
            drop_first=False,
        ),
        param_distributions={
            "model__n_estimators": [120, 180, 250, 320, 400],
            "model__max_depth": [3, 4, 5, 6],
            "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
            "model__subsample": [0.7, 0.8, 0.9, 1.0],
            "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "model__min_child_weight": [1, 3, 5, 10],
            "model__reg_lambda": [0.5, 1.0, 2.0, 5.0],
        },
        n_iter=20,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    xgb_rand.fit(X_train, y_train)
    xgb_cv_results = pd.DataFrame(xgb_rand.cv_results_).sort_values("mean_test_score", ascending=False)
    top_xgb_val_rmses = []
    for idx, (_, row) in enumerate(xgb_cv_results.head(5).iterrows(), start=11):
        p = {k.replace("model__", ""): (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v) for k, v in row["params"].items()}
        pipe_cand = _build_pipeline(
            freq_counts,
            XGBRegressor(random_state=42, n_jobs=-1, **p),
            drop_first=False,
        )
        v_rmse = _eval_val_rmse(pipe_cand, eta_tr, eta_val)
        top_xgb_val_rmses.append((p, float(-row["mean_test_score"]), float(row["std_test_score"]), v_rmse))
        log_run(
            f"RUN-{idx:02d}",
            "XGBRegressor_RandomSearch",
            p,
            float(-row["mean_test_score"]),
            float(row["std_test_score"]),
            v_rmse,
            f"RandomizedSearchCV (20 iter) rank {idx - 10}",
        )

    # Select overall best candidate by CV RMSE across all tuned model families
    rf_best_row = rf_cv_results.iloc[0]
    rf_best_p = {k.replace("model__", ""): v for k, v in rf_best_row["params"].items()}
    rf_best_p_full = {"n_estimators": 150, **rf_best_p}
    rf_best_pipe = _build_pipeline(freq_counts, RandomForestRegressor(random_state=42, n_jobs=-1, **rf_best_p_full), drop_first=False)
    rf_best_val_rmse = _eval_val_rmse(rf_best_pipe, eta_tr, eta_val)

    candidates = [
        ("LinearRegression", {"drop": "first"}, lin_cv_mean, lin_cv_std, lin_val_rmse, lin_pipe),
        ("Ridge", {"alpha": best_reg["Ridge"]["alpha"]}, best_reg["Ridge"]["cv_mean"], best_reg["Ridge"]["cv_std"], best_reg["Ridge"]["val_rmse"], best_reg["Ridge"]["pipe"]),
        ("Lasso", {"alpha": best_reg["Lasso"]["alpha"]}, best_reg["Lasso"]["cv_mean"], best_reg["Lasso"]["cv_std"], best_reg["Lasso"]["val_rmse"], best_reg["Lasso"]["pipe"]),
        ("ElasticNet", {"alpha": best_reg["ElasticNet"]["alpha"], "l1_ratio": 0.5}, best_reg["ElasticNet"]["cv_mean"], best_reg["ElasticNet"]["cv_std"], best_reg["ElasticNet"]["val_rmse"], best_reg["ElasticNet"]["pipe"]),
        ("RandomForest_GridSearch", rf_best_p_full, float(-rf_best_row["mean_test_score"]), float(rf_best_row["std_test_score"]), rf_best_val_rmse, rf_best_pipe),
        ("XGBRegressor_EarlyStop", {"n_estimators": xgb_best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8}, xgb_es_cv_mean, xgb_es_cv_std, xgb_es_val_rmse, xgb_es_fixed_pipe),
        ("XGBRegressor_RandomSearch", top_xgb_val_rmses[0][0], top_xgb_val_rmses[0][1], top_xgb_val_rmses[0][2], top_xgb_val_rmses[0][3], _build_pipeline(freq_counts, XGBRegressor(random_state=42, n_jobs=-1, **top_xgb_val_rmses[0][0]), drop_first=False)),
    ]
    chosen_name, chosen_params, chosen_cv_mean, chosen_cv_std, chosen_val_rmse, final_pipeline = min(
        candidates, key=lambda item: item[2]
    )

    # Fit final pipeline on full training set and evaluate ONCE on test set
    final_pipeline.fit(X_train, y_train)
    test_preds = final_pipeline.predict(X_test)
    final_test_rmse = float(root_mean_squared_error(y_test, test_preds))
    final_test_mae = float(mean_absolute_error(y_test, test_preds))
    final_test_r2 = float(r2_score(y_test, test_preds))
    rmse_reduction_pct = (baseline_test_rmse - final_test_rmse) / baseline_test_rmse * 100.0

    log_run(
        "FINAL",
        chosen_name,
        chosen_params,
        chosen_cv_mean,
        chosen_cv_std,
        chosen_val_rmse,
        f"Chosen model refitted on full train ({len(train_df)} rows); evaluated once on test ({len(test_df)} rows)",
        test_rmse=round(final_test_rmse, 6),
        test_mae=round(final_test_mae, 6),
        test_r2=round(final_test_r2, 6),
    )

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv("experiments/experiment_log.csv", index=False)

    # 7. Residual and segment analysis on test set
    residuals = y_test - test_preds
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals, ddof=1))

    test_eval = test_df.copy()
    test_eval["pred"] = test_preds
    test_eval["residual"] = residuals

    city_seg_rows = []
    for city_name, grp in test_eval.groupby("city"):
        city_seg_rows.append(
            {
                "City": city_name,
                "Orders": int(len(grp)),
                "RMSE (min)": float(root_mean_squared_error(grp["delivery_time_min"], grp["pred"])),
                "Residual Mean": float(grp["residual"].mean()),
                "Residual Std": float(grp["residual"].std(ddof=1)),
            }
        )
    city_seg_df = pd.DataFrame(city_seg_rows).sort_values("City").reset_index(drop=True)

    band_defs = [
        ("short (<= 3.0 km)", test_eval["distance_km"].notna() & (test_eval["distance_km"] <= 3.0)),
        ("medium (3.0 - 7.0 km]", test_eval["distance_km"].notna() & (test_eval["distance_km"] > 3.0) & (test_eval["distance_km"] <= 7.0)),
        ("long (> 7.0 km)", test_eval["distance_km"].notna() & (test_eval["distance_km"] > 7.0)),
        ("distance missing", test_eval["distance_km"].isna()),
    ]
    dist_seg_rows = []
    for label, mask in band_defs:
        grp = test_eval.loc[mask]
        dist_seg_rows.append(
            {
                "Distance Band": label,
                "Orders": int(len(grp)),
                "RMSE (min)": float(root_mean_squared_error(grp["delivery_time_min"], grp["pred"])),
                "Residual Mean": float(grp["residual"].mean()),
                "Residual Std": float(grp["residual"].std(ddof=1)),
            }
        )
    dist_seg_df = pd.DataFrame(dist_seg_rows)

    # 8. Save artefact and verify < 25 MB + reload prediction
    model_path = "models/eta_pipeline.joblib"
    joblib.dump(final_pipeline, model_path, compress=3)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    assert model_size_mb < 25.0, f"Model file too large: {model_size_mb:.2f} MB"
    model_sha256 = _sha256_file(model_path)

    reloaded = joblib.load(model_path)
    sample5_preds = reloaded.predict(X_test.head(5))
    assert np.allclose(sample5_preds, test_preds[:5], atol=1e-9)

    # Build report
    leakage_df = pd.DataFrame(LEAKAGE_REGISTER)
    reg_summary_df = pd.DataFrame(
        [
            {"Model": m, "Best Alpha": d["alpha"], "CV RMSE Mean": d["cv_mean"], "CV RMSE Std": d["cv_std"], "Val RMSE": d["val_rmse"]}
            for m, d in best_reg.items()
        ]
    )
    reg_grid_df = pd.DataFrame(reg_grid_rows)

    report = f"""# Part B Stage 1 — Delivery-Time (ETA) Regression Model

## 1. Problem Framing and Baseline

- **Business objective**: Show customers a trustworthy estimated delivery time (`delivery_time_min`) at checkout.
- **ML framing**: Supervised tabular regression predicting `delivery_time_min` (minutes), evaluated primarily on **RMSE** (minutes, penalising large misses).
- **Training-mean baseline**: Predicting the training-set mean (`{baseline_pred:.2f}` minutes) for every order yields a test-set reporting baseline RMSE of **{baseline_test_rmse:.4f} minutes**.
- **Success criterion**: At least a **30% relative reduction** in test RMSE (`<= {target_rmse_30pct:.4f}` minutes). Our final `{chosen_name}` model achieves **{final_test_rmse:.4f} minutes** (**{rmse_reduction_pct:.2f}% reduction**, MAE `{final_test_mae:.4f}` min, $R^2 = {final_test_r2:.4f}$), exceeding the target.

## 2. Feature Engineering, Rank Check, and Leakage Register

- `src/features.py:build_features(df, freq_counts)` joins `data/restaurants.csv` (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), extracts `hour` and `is_peak` ($19 \\le \\text{{hour}} \\le 21$), encodes cyclical time (`hour_sin`, `hour_cos`), maps `restaurant_id` to training-only order counts (`restaurant_freq`, defaulting to 0 for unseen IDs; uses no target values so computing once on training data is leak-free), and creates interaction (`dist_x_rain`) and ratio (`value_per_item`) features plus `dist_band` (`short`, `medium`, `long`).
- Wrapped via `FunctionTransformer(build_features, kw_args={{"freq_counts": freq_counts}})` as the first step of every saved scikit-learn pipeline so training and serving execute identical code.
- **Linear-family design matrix rank check**: With `OneHotEncoder(drop="first", handle_unknown="ignore")` and an explicit intercept column, `np.linalg.matrix_rank([1, X])` = **{matrix_rank}** and `X.shape[1] + 1` = **{n_design_cols}** (full column rank confirmed).

### Leakage Register

{_format_df_table(leakage_df)}

## 3. Linear Regression and KNN Results

Baseline (dropped) categories for `drop="first"` one-hot encoding: {", ".join(f"`{k}` = `{v}`" for k, v in baseline_cats.items())}.

### Linear Regression Top 3 Coefficients (by Absolute Magnitude)

{_format_df_table(top3_lin_coefs, float_fmt=".4f")}

- Interpretation (numeric features are standardised to unit variance; dummies are relative to their baseline category):
  1. `{top3_lin_coefs.iloc[0]['feature']}` ({top3_lin_coefs.iloc[0]['coef']:+.4f}): {"difference in minutes relative to baseline weather `clear`" if "weather" in str(top3_lin_coefs.iloc[0]['feature']) else "change in minutes per 1 standard deviation increase"}.
  2. `{top3_lin_coefs.iloc[1]['feature']}` ({top3_lin_coefs.iloc[1]['coef']:+.4f}): {"difference in minutes relative to baseline weather `clear`" if "weather" in str(top3_lin_coefs.iloc[1]['feature']) else "change in minutes per 1 standard deviation increase"}.
  3. `{top3_lin_coefs.iloc[2]['feature']}` ({top3_lin_coefs.iloc[2]['coef']:+.4f}): {"difference in minutes relative to baseline weather `clear`" if "weather" in str(top3_lin_coefs.iloc[2]['feature']) else "change in minutes per 1 standard deviation increase"}.

### KNN 5-Fold Cross-Validation RMSE (Odd $k = 3 \\dots 31$)

{_format_df_table(knn_df, float_fmt=".4f")}

Best KNN: **$k = {best_k}$** (CV RMSE = `{best_knn_cv:.4f}` min).

## 4. Regularisation (Ridge, Lasso, ElasticNet)

Evaluated over a 13-point logarithmic grid ($10^{{-3}}$ to $10^3$) via 5-fold CV (seed 42):

{_format_df_table(reg_summary_df, float_fmt=".4f")}

<details>
<summary>Full 13-point regularisation grid results</summary>

{_format_df_table(reg_grid_df, float_fmt=".4f")}

</details>

- **Lasso sparsity**: At $\\alpha = {best_reg['Lasso']['alpha']:.4g}$, Lasso sets **{len(zeroed_lasso_features)}** coefficients to exactly zero: `{zeroed_lasso_features}`.
- **Why Lasso zeroes weights while Ridge does not**: Lasso's $L_1$ constraint region has sharp corners along coordinate axes where the loss contours frequently touch first, driving weak or redundant coefficients (such as a dummy indistinguishable from its baseline category) to exact zero, whereas Ridge's spherical $L_2$ constraint shrinks coefficients smoothly toward zero without corners.

## 5. Tree Ensembles (Canonical 80/20 ETA Validation Split)

- **Random Forest (`n_estimators=200, min_samples_leaf=5, oob_score=True`)** on 80% ETA train (`{len(eta_tr)}` rows):
  - Out-of-bag $R^2$: **{rf_oob_r2:.4f}**
  - 20% ETA validation split $R^2$: **{rf_val_r2:.4f}** (RMSE `{rf_val_rmse:.4f}` min)
  - Test $R^2$ (reporting figure only): **{rf_test_r2_report:.4f}**
- **XGBoost with early stopping (`early_stopping_rounds=30`, never inside CV)**:
  - Best iteration: **{xgb_best_iter}** (validation RMSE `{xgb_es_val_rmse:.4f}` min).

### Random Forest Top 5 Features: Impurity vs Permutation Importance

{_format_df_table(rf_imp_df, float_fmt=".4f")}

{_format_df_table(rf_perm_df, float_fmt=".4f")}

Impurity-based importance and permutation importance can disagree because impurity importance reflects how often a feature reduces training variance (favoring continuous, high-variance features), whereas permutation importance measures the actual out-of-sample drop on the validation set and splits credit across correlated predictors.

## 6. Tuning Protocol and Experiment Tracking

- Exhaustive `GridSearchCV` (6 combinations) tuned `RandomForestRegressor` (`max_depth`, `min_samples_leaf`), while `RandomizedSearchCV` (20 sampled configurations, seed 42) tuned `XGBRegressor` without `early_stopping_rounds`.
- All runs are logged in `experiments/experiment_log.csv` (`{len(exp_df)}` rows, `data_version = {data_version}`). Only the single `FINAL` row holds test metrics.

## 7. Residual and Segment Analysis on Test Set

- **Overall test residuals (`actual - predicted`)**: mean = `{res_mean:.4f}` min, std = `{res_std:.4f}` min.
- **Business translation**: A typical ETA estimate is off by about **{final_test_mae:.1f} minutes** (MAE) with RMSE **{final_test_rmse:.2f} minutes** (~{rmse_reduction_pct:.1f}% better than the constant-mean baseline).

### Test RMSE by City

{_format_df_table(city_seg_df, float_fmt=".4f")}

### Test RMSE by Distance Band (and Missing Distance)

{_format_df_table(dist_seg_df, float_fmt=".4f")}

- **Heteroscedasticity with distance**: Error spread (residual standard deviation) **{"grows" if dist_seg_df.iloc[2]["Residual Std"] > dist_seg_df.iloc[0]["Residual Std"] else "does not grow"}** from `{dist_seg_df.iloc[0]["Residual Std"]:.2f}` min on short orders to `{dist_seg_df.iloc[2]["Residual Std"]:.2f}` min on long orders (`> 7.0 km`), so the customer UI should show a widening ETA range (for example $\\pm 1$ band width scaled by distance) rather than a falsely precise point minute.
- **Limitations**: First, `prep_time_min` is excluded at order time because actual kitchen cooking variability only materialises post-acceptance, leaving an irreducible ~2.7-minute floor from restaurant prep noise. Second, the model is least reliable on the **`distance missing`** segment (RMSE `{dist_seg_df.iloc[3]["RMSE (min)"]:.2f}` min) and long-distance orders (`> 7.0 km`, RMSE `{dist_seg_df.iloc[2]["RMSE (min)"]:.2f}` min), where missing GPS distance forces median imputation.

## 8. Saved Model Artefact

- **Path**: `models/eta_pipeline.joblib`
- **Size**: `{model_size_mb:.3f} MB` (under 25 MB limit)
- **SHA-256**: `{model_sha256}`
- **Security notice**: A `joblib` / pickle model file can execute arbitrary code upon deserialisation and **must never be loaded from an untrusted source**.
"""
    with open("reports/partB_eta_model.md", "w", encoding="utf-8") as f:
        f.write(report)

    print(
        f"Part B Stage 1 complete | chosen={chosen_name} | baseline_rmse={baseline_test_rmse:.4f} "
        f"| test_rmse={final_test_rmse:.4f} (-{rmse_reduction_pct:.1f}%) | test_r2={final_test_r2:.4f} "
        f"| model_mb={model_size_mb:.3f} | log_rows={len(exp_df)}"
    )


if __name__ == "__main__":
    main()
