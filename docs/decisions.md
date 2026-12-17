# Architecture Decision Records and Risk Register

## Decision Records

### ADR-01: Exclude `prep_time_min` at Order Time and Retain `rider_load`
- **Context**: Both Stage 1 (ETA regression) and Stage 2 (cancellation risk) run at checkout / order placement before kitchen preparation finishes. `orders.csv` contains actual realised `prep_time_min` alongside restaurant-level `avg_prep_min` (`restaurants.csv`) and live zone queue `rider_load`.
- **Decision**: Exclude `prep_time_min` from the serving and training feature set as post-acceptance information, retain `rider_load` as observable live dispatch telemetry, and supply `avg_prep_min` via `src/features.py:build_features`. Monitor `prep_time_min` in `mlops/drift.py` strictly as a raw input (`not a model feature`).
- **Consequence**: Eliminates post-order leakage while retaining ~62% RMSE reduction over baseline (`5.58` min test RMSE). Residual variance includes kitchen prep variability (~2.7 min floor), documented in `docs/model_card_eta.md`.

### ADR-02: Embed `build_features` Inside Pickled Scikit-Learn Pipelines via `FunctionTransformer`
- **Context**: Restaurant frequency encoding (`restaurant_freq`) depends on training-set counts, and duplicating feature transforms between offline scripts and FastAPI risks training-serving skew.
- **Decision**: Wrap `src/features.py:build_features(df, freq_counts)` as the first step of both `models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib` via `FunctionTransformer`.
- **Consequence**: Training-only frequency lookups travel inside the serialised artefact, guaranteeing exact offline-vs-API parity (`< 1e-9`) verified in `tests/api_checks.py`. Model files must never be deserialised from untrusted sources.

### ADR-03: Serve Stage 2 `LogisticRegression` Over Stage 3 `CancelMLP`
- **Context**: Stage 3 evaluated a 4,673-parameter PyTorch `CancelMLP` challenger against the Stage 2 `LogisticRegression` winner on the identical Part A test split under asymmetric business costs (INR 120 FN vs INR 15 FP).
- **Decision**: Serve `LogisticRegression` at the cost-tuned OOF threshold (`0.12`) rather than `CancelMLP`.
- **Consequence**: Delivers superior test PR-AUC (`0.3420` vs `0.3167`) and lower expected business cost (`INR 5,079.43` vs `INR 5,788.04` per 1,000 orders), simpler CPU serving without PyTorch inference overhead in `/predict/cancel-risk`, and direct coefficient interpretability alongside XGBoost SHAP audits.

### ADR-04: Deterministic LLM Stub with Live Local Embeddings and Cross-Encoder
- **Context**: The development host has `< 4 GB` free RAM (~1.9 GB available), making simultaneous loading of a local LLM alongside `all-MiniLM-L6-v2`, `ms-marco-MiniLM-L-6-v2`, and ChromaDB prone to OOM paging.
- **Decision**: Run live local `all-MiniLM-L6-v2` (384-d) embeddings, persisted cosine ChromaDB, BM25 + RRF (`k=60`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking, paired with the project's permitted deterministic stub for triage, verbatim policy answering, Level 2 security screening, and overlap judging.
- **Consequence**: Keeps the full end-to-end API responsive and reproducible on CPU without external API keys or paid endpoints; swapping in a local instruction-tuned model later requires replacing only the stub functions in `src/support.py` and `guardrails/input_guard.py`.

---

## Short Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Mitigation |
| --- | --- | --- | --- | --- |
| R-01 | Distance GPS missingness degrades ETA accuracy (`14.17` min RMSE on missing-distance orders) | Medium | High | Surface wider uncertainty bands on orders with missing distance and alert dispatch ops. |
| R-02 | Heavy rain or monsoon shift increases cancellation and ETA error (`PSI > 0.20`) | High | High | Run `mlops/drift.py` daily; trigger shadow retrain when any active feature exceeds PSI `0.20` for two consecutive windows. |
| R-03 | Prompt-injection rephrasings bypass keyword rules in `/support/ask` | Medium | Medium | Enforce two-level `guardrails/input_guard.py`, dense similarity threshold (`0.30`), and `guardrails/output_guard.py` PII/link stripping. |
| R-04 | Unverified `.joblib` artefact deserialisation risk | Low | High | Compute and verify SHA-256 checksums (`reports/partB_eta_model.md`) and never load model files from untrusted sources. |
| R-05 | City-level TPR fluctuations due to low positive counts (`~30` positives per city in test) | Medium | Medium | Audit fairness metrics per release via `scripts/partE_evaluate.py` and evaluate city-calibrated thresholds if disparities persist at larger sample sizes. |
