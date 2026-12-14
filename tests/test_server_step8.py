"""Unit tests for Step 8: FastAPI server and WebSocket hub."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient

from src.server.app import create_app


def test_websocket_streams_tick_alert_and_action_in_order() -> None:
    app = create_app()
    with TestClient(app) as client:
        resp = client.get("/topology")
        assert resp.status_code == 200
        assert len(resp.json()["nodes"]) >= 45

        with client.websocket_connect("/ws") as ws:
            start_resp = client.post(
                "/run",
                json={
                    "seed": 7,
                    "difficulty": "medium",
                    "speedup": 0.0,
                    "response_on": True,
                    "campaigns": ["credential_theft"],
                    "duration_s": 600,
                    "detector": "rules",
                },
            )
            assert start_resp.status_code == 200

            seen_types: list[str] = []
            timestamps: list[int] = []
            deadline = time.monotonic() + 15.0

            while time.monotonic() < deadline:
                msg = ws.receive_json()
                seen_types.append(msg["type"])
                timestamps.append(int(msg["t"]))
                if msg["type"] == "run_status" and msg["data"].get("status") == "completed":
                    break

            assert "tick" in seen_types
            assert "alert" in seen_types
            assert "action" in seen_types

            tick_times = [t for ty, t in zip(seen_types, timestamps, strict=True) if ty == "tick"]
            assert tick_times == sorted(tick_times)

        alerts_resp = client.get("/alerts")
        actions_resp = client.get("/actions")
        metrics_resp = client.get("/metrics")
        assert alerts_resp.status_code == 200 and len(alerts_resp.json()) > 0
        assert actions_resp.status_code == 200 and len(actions_resp.json()) > 0
        assert metrics_resp.status_code == 200 and metrics_resp.json()["alerts_count"] > 0
