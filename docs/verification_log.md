# Verification Log

## 1. End-to-End API Checks (`tests/api_checks.py`)

Command:
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests/api_checks.py
```

Exit code: `0`

```text
API checks PASSED: 200 OK on all endpoints, 422 on invalid items=0, <=1e-9 offline parity on 5 rows, injection refused.
```

## 2. MLOps Release Gates (`mlops/pipeline_gates.py`)

### Passing Run

Command:
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m mlops.pipeline_gates
```

Exit code: `0`

```text
[Gate 1 - Data Quality] PASS: All data-quality checks passed (rows=9568, input_cols=10, preprocessed_cols=31, minority_share=0.0654).
[Gate 2 - Model]        PASS: Model gate passed (ETA RMSE=5.5823 vs 0.70*baseline=10.3247; Cancel PR-AUC=0.3420 vs 2*pos_rate=0.1313).
[Gate 3 - Output]       PASS: Output gate passed (min ETA=22.04 > 0; cancel labels subset of {0, 1}).
```

### Deliberately Failing Run (`--corrupt-constant distance_km`)

Command:
```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m mlops.pipeline_gates --corrupt-constant distance_km
```

Exit code: `1` (non-zero on gate failure)

```text
[Gate 1 - Data Quality] FAIL: Constant feature(s) detected: ['distance_km']
[Gate 2 - Model]        PASS: Model gate passed (ETA RMSE=5.5823 vs 0.70*baseline=10.3247; Cancel PR-AUC=0.3420 vs 2*pos_rate=0.1313).
[Gate 3 - Output]       PASS: Output gate passed (min ETA=22.04 > 0; cancel labels subset of {0, 1}).
```

## 3. Monitoring Simulation (200 Requests) and Sample Prediction Log Lines

- Total predictions: `200`, Total errors: `0`
- Cancel-risk flag gauge (last 100): `0.1400`
- Latency percentiles: **P50 = `15.22` ms**, **P95 = `26.47` ms**, **P99 = `158.46` ms**

### 20 Sample Lines from `logs/predictions.jsonl` (No Raw Payloads or PII)

```jsonl
{"timestamp": "2026-12-17T13:27:08.778271+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 50.1578, "confidence": 1.0, "latency_ms": 16.6312}
{"timestamp": "2026-12-17T13:27:08.796754+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 59.0612, "confidence": 1.0, "latency_ms": 15.0867}
{"timestamp": "2026-12-17T13:27:08.814324+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 57.5807, "confidence": 1.0, "latency_ms": 14.8275}
{"timestamp": "2026-12-17T13:27:08.832330+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 37.4641, "confidence": 1.0, "latency_ms": 15.1424}
{"timestamp": "2026-12-17T13:27:08.852016+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 58.1886, "confidence": 1.0, "latency_ms": 16.4357}
{"timestamp": "2026-12-17T13:27:08.870242+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 50.9036, "confidence": 1.0, "latency_ms": 15.503}
{"timestamp": "2026-12-17T13:27:08.887651+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 78.0027, "confidence": 1.0, "latency_ms": 14.8524}
{"timestamp": "2026-12-17T13:27:08.905069+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 37.321, "confidence": 1.0, "latency_ms": 14.921}
{"timestamp": "2026-12-17T13:27:08.922954+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 59.0149, "confidence": 1.0, "latency_ms": 15.4194}
{"timestamp": "2026-12-17T13:27:08.941668+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 54.6153, "confidence": 1.0, "latency_ms": 15.3561}
{"timestamp": "2026-12-17T13:27:08.958954+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 60.0673, "confidence": 1.0, "latency_ms": 14.8467}
{"timestamp": "2026-12-17T13:27:08.976031+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 45.871, "confidence": 1.0, "latency_ms": 14.6251}
{"timestamp": "2026-12-17T13:27:08.993731+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 61.9337, "confidence": 1.0, "latency_ms": 15.1442}
{"timestamp": "2026-12-17T13:27:09.012950+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 58.8865, "confidence": 1.0, "latency_ms": 16.7304}
{"timestamp": "2026-12-17T13:27:09.030725+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 43.4032, "confidence": 1.0, "latency_ms": 15.2393}
{"timestamp": "2026-12-17T13:27:09.047798+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 53.1971, "confidence": 1.0, "latency_ms": 14.6029}
{"timestamp": "2026-12-17T13:27:09.064972+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 41.2233, "confidence": 1.0, "latency_ms": 14.5505}
{"timestamp": "2026-12-17T13:27:09.081995+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 40.5937, "confidence": 1.0, "latency_ms": 14.6333}
{"timestamp": "2026-12-17T13:27:09.102598+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 61.7063, "confidence": 1.0, "latency_ms": 17.7667}
{"timestamp": "2026-12-17T13:27:09.120774+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 43.4229, "confidence": 1.0, "latency_ms": 15.2441}
```

## 4. Packaging and Container / Local Uvicorn Verification

- **Dockerfile**: Committed at `Dockerfile` (`python:3.12-slim`, caches `requirements.txt` with `--extra-index-url https://download.pytorch.org/whl/cpu`, runs `uvicorn app.main:app --host 0.0.0.0 --port 8000`).
- **Docker build status**: The Docker Desktop Linux engine daemon is unavailable on this Windows host (and drive `C:` has ~0.2 GB free disk space), so `docker build` / `docker run` could not be executed locally; per the dependency table, the committed `Dockerfile` is ready for inspection and the exact same FastAPI application was launched locally via Uvicorn and verified against `/health`:

```powershell
$env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Live `/health` response (`HTTP 200`):

```json
{"status":"ok"}
```
