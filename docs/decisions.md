# Architectural & Implementation Decisions

This log records simple, explicit choices made whenever a requirement has multiple valid interpretations.

## Step 0: Project Scaffold
- **Python runtime**: The host environment runs Python 3.14.4; `pyproject.toml` targets `>=3.11` and configures Ruff for `py311` compatibility so CI and local runs remain compatible with Python 3.11+.
- **Makefile & Windows execution**: `Makefile` provides the standard `simulate`, `run`, `test`, `demo`, `lint`, `features`, `train`, `evaluate`, and `report` targets for Linux/CI/Make users. When running on Windows without GNU `make`, commands execute directly via `python -m pytest` and `python -m ruff check .` (and `python -m ...` equivalents).
- **Dashboard frontend**: Per the Live Simulator build plan, the primary dashboard uses FastAPI static files (`src/server/static/index.html` + `app.js`) with Cytoscape.js and Chart.js rather than Streamlit.
