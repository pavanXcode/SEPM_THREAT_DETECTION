"""Step 12 tests: MLDetector and EnsembleDetector in the live loop."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from src.detect.train import run_training_pipeline
from src.server.app import RunRequest, create_app


def test_ml_detector_live_demo_and_lead_time(tmp_path: Path) -> None:
    if not (Path("models/promoted/promoted.json")).exists():
        run_training_pipeline(
            config_dir=Path("configs"),
            data_root=tmp_path / "datasets",
            registry_dir=Path("models/promoted"),
            train_seeds=[1, 2, 3, 4],
            val_seeds=[21, 22],
            test_seeds=[26],
            duration_s=600,
        )

    ml_req = RunRequest(
        seed=7,
        difficulty="medium",
        speedup=0.0,
        response_on=True,
        campaigns=["credential_theft"],
        duration_s=900,
        detector="ml",
    )
    app = create_app(auto_demo=ml_req)
    with TestClient(app) as client:
        deadline = time.monotonic() + 20.0
        metrics = {}
        while time.monotonic() < deadline:
            metrics = client.get("/metrics").json()
            if metrics.get("status") == "completed":
                break
            time.sleep(0.1)

        assert metrics.get("status") == "completed"
        assert metrics["detector"] == "ml"
        assert metrics["alerts_count"] > 0
        assert metrics["actions_count"] > 0

        alerts = client.get("/alerts").json()
        assert len(alerts[0]["top_features"]) > 0

        cmp_ml = client.post("/compare", json=ml_req.model_dump()).json()
        assert (
            cmp_ml["response_on"]["exfiltrated_bytes"]
            < cmp_ml["response_off"]["exfiltrated_bytes"] * 0.5
        )
