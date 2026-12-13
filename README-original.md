# SML-Bench v1.0 — Scientific Machine Learning Benchmark & Spatial Research Environment

**Project Owner:** Alireza Yazdi · **Initiative:** Institutional AI Tools Initiative  
**Notice:** *SML-Bench is an independent open scientific research and evaluation platform. It does not claim endorsement, collaboration, ownership, or official affiliation with Sharif University or any other institution.*

## Overview

SML-Bench v1.0 is a modular, reproducible ML evaluation workbench combining a **Browser & XR Spatial Console** (TypeScript, Three.js, XR Blocks, SVG scientific charts, Persian/English RTL/LTR UI) with an **Optional Python 3.11+ Local Research Runner** (FastAPI / SQLite / pure-Python & optional NumPy/SciPy).

### Six Research Engines
1. **Engine A — OOD Generalization (`ood`)**: ID vs OOD accuracy, `OOD_Gap = ID_Accuracy - OOD_Accuracy`, Worst-Group Accuracy, Wilson 95% CIs, ECE, MCE, and OOD Detection AUROC.
2. **Engine B — Compositional Generalization (`compositionality`)**: Synthetic attribute-entity-relation generator with strict systematic combination holdouts, Novel Composition Accuracy, Attribute Binding Accuracy, Relation Consistency, and Systematicity Gap.
3. **Engine C — Reasoning Evaluation (`reasoning`)**: Deterministic Exact Match, Token-Level F1, Mathematical Accuracy, Multi-Hop Accuracy, Logical & Counterfactual Consistency, Abstention Quality, Perturbation Consistency, and Calibration.
4. **Engine D — Multimodal Evaluation (`multimodal`)**: Adapter-based Image-Text & Text-Image Retrieval Recall@K, Attribute Binding Error, Cross-Modal Consistency, Group Performance Gap, and Missing-Information Sensitivity (evaluates precomputed descriptors or imported VHELM/JSONL predictions without fabricating vision).
5. **Engine E — Robustness Evaluation (`robustness`)**: Clean vs Corrupted Accuracy, Noise Sensitivity Slope, Perturbation Consistency, and Group-Wise Robustness.
6. **Engine F — Reinforcement Learning (`reinforcement_learning`)**: Multi-seed non-stationary regime-shifting environment comparing Stationary Epsilon-Greedy, Sliding-Window UCB, and Discounted Thompson Sampling via Episode Return, Cumulative Regret, Adaptation Steps, Policy Stability, and Post-Shift Recovery.

## Quick Start

### Browser & XR Spatial Mode (Port 3000)
```bash
npm install
npm run dev       # Starts Vite on http://0.0.0.0:3000
npm run build     # Production bundle
npm run lint      # TypeScript strict check
```

### Automated Tests
```bash
# TypeScript Core & All 6 Engines End-to-End
node --experimental-strip-types --test tests/test_frontend_core.ts

# Python Backend Test Suite (stdlib-compatible, zero external deps required)
python3 -m unittest discover -s backend/tests -v
```

### Python Local Research Runner (Optional)
```bash
python3 -m backend.app.api.server   # Runs REST API on http://127.0.0.1:8000
# Or with FastAPI + Uvicorn installed:
# uvicorn backend.app.api.server:app --host 127.0.0.1 --port 8000
```
