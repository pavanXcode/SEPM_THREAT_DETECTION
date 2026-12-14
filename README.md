# Sentinel Range

**AI-Enabled Synthetic Network Environment for Predictive Cyber Threat Analysis and Automated Security Response.**

Sentinel Range is a closed-loop synthetic security range that simulates a virtual enterprise network (40+ workstations, web/DB/file/mail/auth servers, DMZ, admin subnet, and external endpoints), replays multi-stage cyber attack campaigns with seeded determinism, extracts identical streaming and batch behavioral window features, detects and predicts attack stages with explainable AI models (PyTorch Autoencoder, XGBoost + SHAP, PyTorch LSTM, and risk fusion), and executes guardrail-bounded automated containment inside the simulation while measuring detection quality, prediction lead time, and damage avoided against a no-response baseline.

## Architecture

```
Simulator (1s tick loop) --> EventBus --> StreamingWindowBuilder --> Detector (Rules | ML | Ensemble)
       ^                                                                        |
       |                                                                        v
  NetworkState <------------- ResponseEngine (YAML Playbooks + Guardrails) <-- Alerts
       |                                        |
       +-------- WebSocket Hub (/ws) ---------->+--> Live Dashboard (Cytoscape.js + Chart.js)
```

## Quick Start

### 1. Live Demo (Dashboard + Real-Time Simulation)

```bash
python -m src.server.app --demo --seed 7 --detector rules --speedup 30
# Or with GNU Make:
make demo
make demo DETECTOR=ml
```

Open `http://127.0.0.1:8000/` to view the live Cytoscape network map, alert feed with plain-language SHAP/rule reasons, next-stage prediction bars, automated response timeline, ground-truth overlay toggle, and one-click **Compare OFF vs ON** side-by-side damage analysis.

### 2. Docker Compose

```bash
docker compose up --build
```

### 3. Train ML Models, Evaluate & Generate Report

```bash
python -m src.detect.train          # 30-seed train/val/test split + MLflow + models/promoted/
python -m src.evaluation.report     # 5 experiments (20 test seeds) -> docs/results/report.html
```

### 4. Lint & Tests

```bash
ruff check .
pytest
```

## Limitations & Scope Boundary

All network hosts, traffic flows, authentication events, DNS queries, and containment actions in Sentinel Range are **synthetically simulated in memory**. Nothing touches a real network, socket, or host. Results demonstrate closed-loop detection, prediction, and containment behavior in simulation and are not proven on production enterprise networks without real-telemetry validation, access control, and human oversight.
