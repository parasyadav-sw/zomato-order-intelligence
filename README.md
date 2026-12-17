# Zomato Order Intelligence Platform

An end-to-end, reproducible machine-learning and MLOps capstone project covering synthetic order data auditing, delivery-time (ETA) regression, rare-event cancellation-risk classification (with cost-tuned thresholding, SHAP explanations, and a PyTorch neural-network challenger), customer intelligence (K-Means segmentation, PCA, anomaly detection, and item-based collaborative filtering), a guardrail-protected RAG support assistant, and a served, monitored, drift-checked, fairness-audited FastAPI service.

All data in this repository is synthetic and deterministic (seed `2026` in `data/generate_data.py`, seed `42` across all modelling and evaluation scripts); no real Zomato data, policy, or system is involved.

---

## Stack and Free-Path Choices

- **Python & Pinned Libraries**: Developed and verified on **Python 3.13.11** (Windows 64-bit) with exact package versions pinned in `requirements.txt` (`numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.15.3`, `scikit-learn==1.7.2`, `imbalanced-learn==0.14.0`, `xgboost==3.1.1`, `shap==0.50.0`, `torch==2.9.1+cpu`, `joblib==1.5.2`, `fastapi==0.124.4`, `uvicorn==0.38.0`, `pydantic==2.12.5`, `httpx==0.28.1`, `transformers==4.57.6`, `sentence-transformers==5.2.0`, `chromadb==1.3.5`, `rank-bm25==0.2.2`, `langchain-text-splitters==1.0.0`, `pytest==8.4.2`).
- **Local Language Model (Triage, Answer Generation, Guardrail Level 2, Judge)**: Because this machine has ~1.9 GB of free physical RAM (`< 4 GB` required to hold a 0.5B LLM alongside embeddings, cross-encoder, and ChromaDB on CPU), the pipeline uses the deterministic stub (`src/support.py`, `guardrails/input_guard.py`) with the exact required signatures (`classify_ticket(text, prompt)`, `answer(question)`, `judge_answer(...)`, `level2_security_check(text)`), as specified in the project dependency table.
- **Embedding Model**: Local Hugging Face `all-MiniLM-L6-v2` (384-dimensional, `normalize_embeddings=True`).
- **Cross-Encoder Re-Ranker**: Local Hugging Face `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Vector Store**: Persisted local `chromadb` collection (`help_center`, cosine space) in `chroma_store/` (listed in `.gitignore`; rebuilt on demand by `scripts/partD_build_index.py`).
- **Containerisation**: `Dockerfile` is committed (`python:3.12-slim`, CPU PyTorch wheel index). Because the Docker Desktop Linux daemon was unavailable on this Windows host (with ~0.2 GB free space on `C:`), the container build could not be executed locally; the identical FastAPI server was launched and verified directly via Uvicorn (`docs/verification_log.md`).

---

## Initial Setup (Run from Repository Root)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --only-binary :all: --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
```

---

## Data Dictionary

Generated deterministically via `python data/generate_data.py` (seed `2026`).

### `orders.csv` (12,400 raw rows = 12,000 unique orders + 400 exact duplicates, deliberately dirty)

| Column | Meaning |
| --- | --- |
| `order_id` | Unique order identifier (100001 to 112000 before deduplication) |
| `customer_id` | Foreign key joining to `customers.csv` |
| `restaurant_id` | Foreign key joining to `restaurants.csv` |
| `order_ts` | Order timestamp stored as text in two formats (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) |
| `city` | Delivery city (`Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune`) with noisy case, spaces, and `"Bangalore"` |
| `items` | Number of items in the basket (25 raw rows intentionally set to `0`) |
| `order_value_inr` | Basket value in Indian Rupees (1,200 rows stored as text like `"INR 1,240"`) |
| `distance_km` | Restaurant-to-customer distance in km (4% missing; 15 rows set to `-1.0`) |
| `prep_time_min` | Realised kitchen preparation time in minutes (3% missing; excluded at serving) |
| `rider_load` | Orders already assigned to the rider at placement (3% missing; kept at serving) |
| `weather` | Weather condition (`clear`, `rain`, `heavy_rain`, or literal `"NA"` text in 240 rows) |
| `payment_mode` | Payment method (`upi`, `card`, `cod`, `wallet`) |
| `promo_used` | Binary flag indicating whether a promo code was applied (`0`/`1`) |
| `delivery_time_min` | Observed delivery duration in minutes (target of Part B Stage 1) |
| `cancelled` | Binary cancellation outcome (`0`/`1`, ~6.5% positive rate; target of Part B Stage 2 & 3) |
| `refund_issued` | Post-outcome refund flag (`0`/`1`), intentionally leaky if used at order time |

### Other Generated Files

- `restaurants.csv`: 240 restaurants with `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, and `price_tier` (`1` to `3`).
- `customers.csv`: 1,800 customers across three latent behavioural segments (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`).
- `interactions.csv`: Separate sparse rating panel (`19,694` rows over `3,000` panel `user_id`s x `80` `restaurant_id`s, `rating` `1` to `5`; `user_id` is distinct from `customers.csv`).
- `tickets.csv`: 600 synthetic customer support tickets (`ticket_id`, `text`, `category` across 6 balanced classes).
- `help_center.json`: 18 platform policy documents (`doc_id`, `text`).
- `golden_set.json`: 16 evaluation questions paired with `expected_doc_id` from `help_center.json`.
- `anomaly_truth.csv`: `order_id` list for the 120 orders injected with abnormal baskets (`25` to `39` items, `INR 14,000` to `40,000`).

---

## Repository Layout

```text
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/        generate_data.py, generated CSV/JSONs, train/test splits, oos_questions.json
src/         cleaning.py, features.py, support.py
scripts/     partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py,
             partC_intelligence.py, partD_build_index.py, partD_support.py, partE_evaluate.py
reports/     partA_data_audit.md .. partE_serving_and_responsible_ai.md
experiments/ experiment_log.csv
models/      eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, rag_threshold.json
prompts/     triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/         main.py (FastAPI)
guardrails/  input_guard.py, output_guard.py
mlops/       pipeline_gates.py, monitoring.py, drift.py
tests/       api_checks.py
docs/        verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/        predictions.jsonl (gitignored runtime output)
chroma_store/ persisted ChromaDB collection (gitignored; rebuilt by partD_build_index.py)
```

---

## Ordered Reproduction Commands (`PYTHONPATH=.`)

Run every command from the repository root (`$env:PYTHONPATH="."` in PowerShell, or `PYTHONPATH=.` in POSIX shells):

1. **Generate synthetic dataset**
   ```powershell
   .\.venv\Scripts\python.exe data/generate_data.py
   ```
   Printed output:
   `orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400`

2. **Part A — Clean, split, impute, audit, and run statistical tests**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partA_clean_and_audit.py
   ```
   Printed result:
   `Part A complete | clean=11960 | train=9568 | test=2392 | outliers(train=124, test=30) | max_diff=1.07e-13`

3. **Part B Stage 1 — Delivery-time (ETA) regression**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_eta.py
   ```
   Printed result:
   `Part B Stage 1 complete | chosen=Lasso | baseline_rmse=14.7496 | test_rmse=5.5823 (-62.2%) | test_r2=0.8567 | model_mb=0.003 | log_rows=16`

4. **Part B Stage 2 — Cancellation-risk classifier, cost threshold, and SHAP**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_cancel.py
   ```
   Printed result:
   `Part B Stage 2 complete | best=(a) LogisticRegression (default) | thr=0.12 | test_pr_auc=0.3420 | test_cost_tuned=5079.43 | test_cost_0.5=7180.18 | model_mb=0.003`

5. **Part B Stage 3 — PyTorch neural-network challenger**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partB_neural.py
   ```
   Printed result:
   `Part B Stage 3 complete | params=4673 | best_epoch=7/15 | mlp_pr_auc=0.3167 | mlp_cost=5788.04 | stage2_pr_auc=0.3420 | stage2_cost=5079.43`

6. **Part C — Customer segmentation, anomaly detection, and collaborative filtering**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partC_intelligence.py
   ```
   Printed result:
   `Part C complete | K=3 (Dunn=0.3342) | ISO_F1=0.9750 | CF_RMSE=1.0055 (vs global 1.1751)`

7. **Part D (Step 1) — Rebuild persisted ChromaDB retrieval index**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_build_index.py
   ```
   Printed result:
   `Embedding model: all-MiniLM-L6-v2 | dim=384 | count=18`

8. **Part D (Step 2) — Triage, 4-way retrieval benchmark, guardrails, and judge**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partD_support.py
   ```
   Printed result:
   `Part D complete | triage_fs_acc=0.95 | best_ret=Reranked (CrossEncoder) | thr=0.30 | judge_acc_mean=5.00 | mad8=1.25`

9. **Part E — Drift, fairness, 200-request monitoring simulation, gates, and API checks**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe scripts/partE_evaluate.py
   ```
   Printed result:
   `Monitoring 200 reqs | total=200 | errors=0 | cancel_flag_rate=0.1400 | P50=15.22ms | P95=26.47ms | P99=158.46ms`

---

## Running the API and Verification Checks

Start the FastAPI service locally (after rebuilding `chroma_store/` with `scripts/partD_build_index.py`):

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run the API integration tests and MLOps release gates:

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests/api_checks.py
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m mlops.pipeline_gates
```
