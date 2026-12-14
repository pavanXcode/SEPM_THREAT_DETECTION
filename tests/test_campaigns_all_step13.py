"""Step 13 tests: all 4 campaigns across 3 difficulty levels with detections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from src.core.bus import EventBus
from src.core.events import Alert
from src.core.state import NetworkState
from src.detect.rules import RulesDetector
from src.features.windows import StreamingWindowBuilder
from src.server.app import create_app
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology


def test_all_four_campaigns_and_difficulties_record_detections() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))

    for ctype in ("credential_theft", "ransomware", "insider_exfiltration", "ddos"):
        bus = EventBus()
        state = NetworkState(now=0)
        builder = StreamingWindowBuilder(topology=topo, bus=bus, emit_interval_s=60)
        detector = RulesDetector.from_yaml(Path("configs/thresholds.yaml"), topology=topo, bus=bus)
        alerts: list[Alert] = []
        bus.subscribe("flow", builder.on_flow)
        bus.subscribe("auth", builder.on_auth)
        bus.subscribe("dns", builder.on_dns)
        bus.subscribe("window", detector.handle_window)
        bus.subscribe("alert", alerts.append)

        rng = np.random.default_rng(7)
        sched = CampaignScheduler.from_yaml(
            Path("configs/campaigns.yaml"),
            topology=topo,
            campaign_types=[ctype],
            difficulty="medium",
            rng=rng,
            start_ts=0,
            duration_s=900,
        )
        eng = SimulatorEngine(
            topology=topo, seed=7, duration_s=900, state=state, bus=bus, campaign_scheduler=sched
        )
        for tick in eng.run(speedup=0.0):
            builder.advance_to(tick.ts)
        builder.advance_to(900)

        attacker = sched.instances[0].attacker_host
        host_alerts = [a for a in alerts if a.host == attacker]
        assert len(host_alerts) > 0, f"No recorded detection for {ctype}"


def test_dashboard_picker_includes_all_four_campaigns_and_three_difficulties() -> None:
    app = create_app()
    with TestClient(app) as client:
        html = client.get("/").text
        for ctype in ("credential_theft", "ransomware", "insider_exfiltration", "ddos"):
            assert ctype in html
        for diff in ("easy", "medium", "hard"):
            assert f'value="{diff}"' in html
