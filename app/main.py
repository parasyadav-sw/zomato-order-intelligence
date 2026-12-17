"""FastAPI serving layer for ETA prediction, cancellation risk, and grounded support."""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mlops.monitoring import MONITOR
from src.features import CATEGORICAL_FEATURES, MODEL_INPUT_COLUMNS, NUMERIC_FEATURES
from src.support import HelpCenterRetriever, answer_question

REPO_ROOT = Path(__file__).resolve().parent.parent
ETA_MODEL_PATH = REPO_ROOT / "models" / "eta_pipeline.joblib"
CANCEL_MODEL_PATH = REPO_ROOT / "models" / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = REPO_ROOT / "models" / "cancel_threshold.json"
RAG_THRESHOLD_PATH = REPO_ROOT / "models" / "rag_threshold.json"

ETA_MODEL_VERSION = "eta-lasso-v1.0.0"
CANCEL_MODEL_VERSION = "cancel-logreg-v1.0.0"
SUPPORT_MODEL_VERSION = "support-rag-v1.0.0"


class OrderRequest(BaseModel):
    restaurant_id: int = Field(..., ge=1)
    order_ts: str = Field(..., min_length=10)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0)
    distance_km: float = Field(..., gt=0)
    rider_load: int = Field(..., ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1)


_STATE: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    _STATE["eta_pipeline"] = joblib.load(ETA_MODEL_PATH)
    _STATE["cancel_pipeline"] = joblib.load(CANCEL_MODEL_PATH)
    with open(CANCEL_THRESHOLD_PATH, "r", encoding="utf-8") as f:
        _STATE["cancel_threshold"] = float(json.load(f)["threshold"])
    if RAG_THRESHOLD_PATH.exists():
        with open(RAG_THRESHOLD_PATH, "r", encoding="utf-8") as f:
            rag_cfg = json.load(f)
            _STATE["rag_threshold"] = float(rag_cfg["threshold"])
            _STATE["rag_strategy"] = str(rag_cfg.get("best_retriever", "rerank"))
    else:
        _STATE["rag_threshold"] = 0.35
        _STATE["rag_strategy"] = "rerank"
    try:
        _STATE["retriever"] = HelpCenterRetriever(use_reranker=True)
    except Exception:
        _STATE["retriever"] = None
    yield
    _STATE.clear()


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    MONITOR.record_error()
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


def _order_to_df(req: OrderRequest) -> pd.DataFrame:
    row = req.model_dump()
    return pd.DataFrame([{col: row[col] for col in MODEL_INPUT_COLUMNS}])


@app.get("/")
def root() -> Dict[str, str]:
    return {
        "message": "Welcome to the Zomato Order Intelligence Platform API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/info")
def info() -> Dict[str, Any]:
    return {
        "models": {
            "eta": {"name": type(_STATE["eta_pipeline"].named_steps["model"]).__name__, "version": ETA_MODEL_VERSION},
            "cancel_risk": {
                "name": type(_STATE["cancel_pipeline"].named_steps["model"]).__name__,
                "version": CANCEL_MODEL_VERSION,
                "threshold": _STATE["cancel_threshold"],
            },
            "support_assistant": {"version": SUPPORT_MODEL_VERSION, "rag_threshold": _STATE["rag_threshold"]},
        },
        "input_columns": MODEL_INPUT_COLUMNS,
        "engineered_numeric_features": NUMERIC_FEATURES,
        "engineered_categorical_features": CATEGORICAL_FEATURES,
        "excluded_order_features": ["order_id", "customer_id", "prep_time_min", "refund_issued", "delivery_time_min", "cancelled"],
    }


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    return MONITOR.snapshot()


@app.post("/predict/eta")
def predict_eta(req: OrderRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = _order_to_df(req)
    eta = float(_STATE["eta_pipeline"].predict(df)[0])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    MONITOR.record_prediction(
        endpoint="/predict/eta",
        model_version=ETA_MODEL_VERSION,
        prediction=round(eta, 4),
        confidence=1.0,
        latency_ms=latency_ms,
    )
    return {
        "eta_minutes": eta,
        "model_version": ETA_MODEL_VERSION,
    }


@app.post("/predict/cancel-risk")
def predict_cancel_risk(req: OrderRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    df = _order_to_df(req)
    prob = float(_STATE["cancel_pipeline"].predict_proba(df)[0, 1])
    thr = float(_STATE["cancel_threshold"])
    flag = int(prob >= thr)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    MONITOR.record_prediction(
        endpoint="/predict/cancel-risk",
        model_version=CANCEL_MODEL_VERSION,
        prediction=flag,
        confidence=prob,
        latency_ms=latency_ms,
        cancel_flag=flag,
    )
    return {
        "cancel_probability": prob,
        "flag": flag,
        "threshold": thr,
        "model_version": CANCEL_MODEL_VERSION,
    }


@app.post("/support/ask")
def support_ask(req: SupportRequest) -> Dict[str, Any]:
    t0 = time.perf_counter()
    res = answer_question(
        req.question,
        retriever=_STATE.get("retriever"),
        strategy=_STATE.get("rag_strategy", "rerank"),
        threshold=_STATE.get("rag_threshold", 0.35),
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    MONITOR.record_prediction(
        endpoint="/support/ask",
        model_version=SUPPORT_MODEL_VERSION,
        prediction="refused" if res["refused"] else "answered",
        confidence=float(res.get("top_dense_sim", 0.0)),
        latency_ms=latency_ms,
    )
    return {
        "answer": res["answer"],
        "refused": bool(res["refused"]),
        "sources": res["sources"],
        "guardrails": res["guardrails"],
    }
