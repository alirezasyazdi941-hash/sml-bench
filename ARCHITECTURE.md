# Architecture & Technical Specification (SML-Bench v1.0)

## Hybrid Three-Mode Architecture
- **Mode 1 — Browser Mode (`src/`)**: Runs dataset import (JSON/JSONL/CSV), validation, 8-vector leakage auditing, all 6 evaluation engines, paired statistical hypothesis testing, 3D XR Blocks / Three.js manifold visualization (with static fallback), and HTML/JSON/CSV/PDF report generation directly in the browser.
- **Mode 2 — Local Research Runner (`backend/`)**: Python 3.11+ FastAPI/HTTP service with SQLite append-only experiment persistence (`backend/app/core/sqlite_store.py`) and matching pure-Python engines (`backend/app/engines/all_engines.py`).
- **Mode 3 — External Model Adapter (`src/models/adapters.ts`)**: Supports JSONL imported predictions (`sample_id, prediction, confidence, abstained, retrieval_scores, generated_caption`) and explicitly configured HTTP/HTTPS REST endpoints.

## Core Subsystems
| Subsystem | Frontend Module | Backend Module |
|---|---|---|
| Schemas & Hashes | `src/schemas/types.ts` | `backend/app/schemas/models.py` |
| Dataset Registry & Validator | `src/datasets/registry.ts`, `validator.ts` | `backend/app/datasets/loader_and_auditor.py` |
| Leakage Auditor | `src/datasets/leakageAuditor.ts` | `backend/app/datasets/loader_and_auditor.py` |
| Benchmark Engines (A–F) | `src/engines/*.ts` | `backend/app/engines/all_engines.py` |
| Statistical Engine | `src/statistics/statsEngine.ts` | `backend/app/statistics/stats.py` |
| Reproducibility & Audit | `src/core/reproducibility.ts`, `auditLogger.ts` | `backend/app/core/reproducibility.py`, `sqlite_store.py` |
| Spatial 3D & XR Deck | `src/spatial/SMLSpatialScene.ts` | — |
| Localization (FA/EN) | `src/locales/i18n.ts` | — |
| Reports | `src/reports/generator.ts` | — |
