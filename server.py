"""FastAPI REST server with stdlib HTTPServer fallback for local Python Research Runner."""
from __future__ import annotations
import json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

from ..core.reproducibility import compute_sha256, get_environment_metadata
from ..core.sqlite_store import SQLiteStore
from ..datasets.loader_and_auditor import audit_dataset_leakage
from ..engines.all_engines import (
    run_compositionality_engine,
    run_multimodal_engine,
    run_ood_engine,
    run_reasoning_engine,
    run_rl_engine,
    run_robustness_engine,
)
from ..schemas.models import SCHEMA_VERSION, SOFTWARE_VERSION
from ..security.validation import SlidingWindowRateLimiter

store = SQLiteStore()
rate_limiter = SlidingWindowRateLimiter(max_requests=120, window_seconds=60.0)

def execute_benchmark_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    benchmark = payload.get("benchmark", "ood")
    samples = payload.get("samples", [])
    seed = int(payload.get("seed", 42))
    if benchmark == "ood":
        metrics = run_ood_engine(samples, invariant_penalty=float(payload.get("invariant_penalty", 0.0)))
    elif benchmark == "compositionality":
        metrics = run_compositionality_engine(samples, factorized=bool(payload.get("factorized", True)))
    elif benchmark == "reasoning":
        metrics = run_reasoning_engine(samples, payload.get("predictions", {}))
    elif benchmark == "multimodal":
        metrics = run_multimodal_engine(samples)
    elif benchmark == "robustness":
        metrics = run_robustness_engine(samples, payload.get("predictions", {}))
    elif benchmark == "reinforcement_learning":
        metrics = run_rl_engine(seed=seed)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    now = datetime.now(timezone.utc).isoformat()
    record = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": payload.get("experiment_id", f"PY-EXP-{int(datetime.now().timestamp())}"),
        "benchmark": benchmark,
        "model_id": payload.get("model_id", "PY-BASELINE"),
        "dataset_id": payload.get("dataset_id", "PY-DATASET"),
        "seed": seed,
        "status": "completed",
        "created_at": now,
        "metrics": metrics,
        "environment": get_environment_metadata(),
        "experiment_hash": compute_sha256({"benchmark": benchmark, "seed": seed, "model_id": payload.get("model_id")}),
        "result_hash": compute_sha256(metrics),
    }
    store.save_experiment(record)
    return record

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    app = FastAPI(title="SML-Bench Research Runner API", version=SOFTWARE_VERSION)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "version": SOFTWARE_VERSION}

    @app.get("/api/experiments")
    def list_experiments() -> Dict[str, Any]:
        return {"experiments": store.list_experiments()}

    @app.post("/api/experiments/run")
    def run_experiment(payload: Dict[str, Any]) -> Dict[str, Any]:
        if not rate_limiter.allow("local"):
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        try:
            return execute_benchmark_payload(payload)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/datasets/audit")
    def audit_dataset(payload: Dict[str, Any]) -> Dict[str, Any]:
        return audit_dataset_leakage(payload.get("samples", []))
except ImportError:
    app = None  # FastAPI optional; stdlib HTTP fallback available below

def run_stdlib_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/api/health":
                self._send(200, {"status": "ok", "version": SOFTWARE_VERSION})
            elif self.path == "/api/experiments":
                self._send(200, {"experiments": store.list_experiments()})
            else:
                self._send(404, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if self.path == "/api/experiments/run":
                self._send(200, execute_benchmark_payload(data))
            elif self.path == "/api/datasets/audit":
                self._send(200, audit_dataset_leakage(data.get("samples", [])))
            else:
                self._send(404, {"error": "Not found"})

        def _send(self, code: int, body: Dict[str, Any]) -> None:
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    HTTPServer((host, port), Handler).serve_forever()

if __name__ == "__main__":
    run_stdlib_server()
