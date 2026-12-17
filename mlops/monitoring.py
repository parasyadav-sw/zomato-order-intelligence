"""Structured prediction logging and in-memory monitoring metrics (counters, gauge, latencies)."""

from __future__ import annotations

import json
import os
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Deque, Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "logs" / "predictions.jsonl"


class MonitoringRegistry:
    """Thread-safe prediction metrics and JSONL logger."""

    def __init__(self, log_path: Path | str = LOG_PATH) -> None:
        self.log_path = Path(log_path)
        self._lock = Lock()
        self.total_predictions: int = 0
        self.total_errors: int = 0
        self._recent_cancel_flags: Deque[int] = deque(maxlen=100)
        self._latencies_ms: List[float] = []

    def reset(self) -> None:
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self._recent_cancel_flags.clear()
            self._latencies_ms.clear()

    def record_error(self) -> None:
        with self._lock:
            self.total_errors += 1

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: object,
        confidence: float,
        latency_ms: float,
        cancel_flag: int | None = None,
    ) -> Dict[str, object]:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        with self._lock:
            self.total_predictions += 1
            self._latencies_ms.append(float(latency_ms))
            if cancel_flag is not None:
                self._recent_cancel_flags.append(int(cancel_flag))
            os.makedirs(self.log_path.parent, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        return entry

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            flag_rate = (
                float(sum(self._recent_cancel_flags) / len(self._recent_cancel_flags))
                if self._recent_cancel_flags
                else 0.0
            )
            if self._latencies_ms:
                arr = np.asarray(self._latencies_ms, dtype=float)
                p50 = float(np.percentile(arr, 50))
                p95 = float(np.percentile(arr, 95))
                p99 = float(np.percentile(arr, 99))
                mean_ms = float(np.mean(arr))
            else:
                p50 = p95 = p99 = mean_ms = 0.0
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_rate_last_100": round(flag_rate, 4),
                "cancel_window_count": len(self._recent_cancel_flags),
                "latency_ms": {
                    "mean": round(mean_ms, 4),
                    "p50": round(p50, 4),
                    "p95": round(p95, 4),
                    "p99": round(p99, 4),
                    "count": len(self._latencies_ms),
                },
            }


MONITOR = MonitoringRegistry()
