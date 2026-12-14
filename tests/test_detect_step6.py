"""Unit tests for Step 6: Rule-based detector and stage tracker."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.bus import EventBus
from src.core.events import Alert
from src.detect.rules import RulesDetector
from src.features.windows import StreamingWindowBuilder
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology


def test_credential_theft_recon_alert_and_brute_force_prediction() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    bus = EventBus()
    builder = StreamingWindowBuilder(topology=topo, bus=bus, emit_interval_s=60)
    detector = RulesDetector.from_yaml(Path("configs/thresholds.yaml"), topology=topo, bus=bus)

    bus.subscribe("flow", builder.on_flow)
    bus.subscribe("auth", builder.on_auth)
    bus.subscribe("dns", builder.on_dns)
    bus.subscribe("window", detector.handle_window)

    alerts: list[Alert] = []
    predictions: list[dict] = []
    bus.subscribe("alert", alerts.append)
    bus.subscribe("prediction", predictions.append)

    rng = np.random.default_rng(7)
    sched = CampaignScheduler.from_yaml(
        Path("configs/campaigns.yaml"),
        topology=topo,
        campaign_types=["credential_theft"],
        difficulty="medium",
        rng=rng,
        start_ts=0,
        duration_s=900,
    )
    eng = SimulatorEngine(
        topology=topo,
        seed=7,
        duration_s=900,
        bus=bus,
        campaign_scheduler=sched,
    )

    for tick in eng.run(speedup=0.0):
        builder.advance_to(tick.ts)
    builder.advance_to(900)

    camp = sched.instances[0]
    recon_stage = camp.stages[0]
    bf_stage = camp.stages[1]

    attacker_alerts = [a for a in alerts if a.host == camp.attacker_host]
    assert len(attacker_alerts) > 0

    recon_alerts = [
        a for a in attacker_alerts if recon_stage.start_ts <= a.ts <= recon_stage.end_ts + 60
    ]
    assert len(recon_alerts) > 0, "Expected at least one alert during recon"

    first_recon_alert = recon_alerts[0]
    assert "distinct ports" in first_recon_alert.top_features[0]
    assert first_recon_alert.next_stage_probs.get("brute_force", 0.0) >= 0.5

    # Prediction of brute_force published before the brute_force stage starts (or before burst ends)
    bf_preds = [
        p
        for p in predictions
        if p["host"] == camp.attacker_host
        and p["next_stage_probs"].get("brute_force", 0.0) >= 0.5
        and p["ts"] <= bf_stage.start_ts + 60
    ]
    assert len(bf_preds) > 0
