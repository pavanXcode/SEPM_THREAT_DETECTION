"""Unit and smoke tests for Step 9: Dashboard UI assets and compare endpoint."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.server.app import create_app


def test_dashboard_static_assets_and_compare_mode() -> None:
    app = create_app()
    with TestClient(app) as client:
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        html = html_resp.text
        for required_id in (
            "network-map-panel",
            "alert-feed-panel",
            "prediction-panel",
            "response-timeline-panel",
            "metrics-panel",
            "controls-panel",
            "compare-panel",
            "gt-overlay-box",
        ):
            assert required_id in html

        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/styles.css").status_code == 200

        cmp_resp = client.post(
            "/compare",
            json={
                "seed": 7,
                "difficulty": "medium",
                "speedup": 0.0,
                "response_on": True,
                "campaigns": ["credential_theft"],
                "duration_s": 900,
                "detector": "rules",
            },
        )
        assert cmp_resp.status_code == 200
        data = cmp_resp.json()
        exfil_off = data["response_off"]["exfiltrated_bytes"]
        exfil_on = data["response_on"]["exfiltrated_bytes"]
        assert exfil_off > 50_000
        assert exfil_on < exfil_off * 0.25
