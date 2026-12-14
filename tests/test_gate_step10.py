"""Step 10 Vertical Slice Gate: live end-to-end rules + response vs response OFF."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from src.server.app import RunRequest, create_app


def test_step10_vertical_slice_gate() -> None:
    demo_req = RunRequest(
        seed=7,
        difficulty="medium",
        speedup=0.0,
        response_on=True,
        campaigns=["credential_theft"],
        duration_s=900,
        detector="rules",
    )
    app = create_app(auto_demo=demo_req)
    with TestClient(app) as client:
        deadline = time.monotonic() + 15.0
        metrics = {}
        while time.monotonic() < deadline:
            metrics = client.get("/metrics").json()
            if metrics.get("status") == "completed":
                break
            time.sleep(0.1)

        assert metrics.get("status") == "completed"
        assert metrics["alerts_count"] > 0
        assert metrics["actions_count"] > 0

        cmp = client.post("/compare", json=demo_req.model_dump()).json()
        off_bytes = cmp["response_off"]["exfiltrated_bytes"]
        on_bytes = cmp["response_on"]["exfiltrated_bytes"]
        assert off_bytes > 50_000
        assert on_bytes < off_bytes * 0.25
