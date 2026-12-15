"""Unit tests for Step 7: Response engine, guardrails, and audit log."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.core.bus import EventBus
from src.core.events import Alert
from src.core.state import NetworkState
from src.detect.rules import RulesDetector
from src.features.windows import StreamingWindowBuilder
from src.response.engine import ResponseEngine
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology


def _run_closed_loop(
    seed: int, response_on: bool, audit_path: Path | None = None
) -> tuple[int, int]:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    bus = EventBus()
    state = NetworkState(now=0)
    builder = StreamingWindowBuilder(topology=topo, bus=bus, emit_interval_s=60)
    detector = RulesDetector.from_yaml(Path("configs/thresholds.yaml"), topology=topo, bus=bus)
    resp = ResponseEngine.from_yaml(
        Path("configs/playbooks.yaml"),
        topology=topo,
        state=state,
        bus=bus,
        audit_path=audit_path,
        enabled=response_on,
    )

    bus.subscribe("flow", builder.on_flow)
    bus.subscribe("auth", builder.on_auth)
    bus.subscribe("dns", builder.on_dns)
    bus.subscribe("window", detector.handle_window)
    bus.subscribe("alert", resp.handle_alert)
    bus.subscribe("window", resp.handle_window)

    rng = np.random.default_rng(seed)
    sched = CampaignScheduler.from_yaml(
        Path("configs/campaigns.yaml"),
        topology=topo,
        campaign_types=["credential_theft"],
        difficulty="medium",
        rng=rng,
        start_ts=0,
        duration_s=1200,
    )
    eng = SimulatorEngine(
        topology=topo,
        seed=seed,
        duration_s=1200,
        state=state,
        bus=bus,
        campaign_scheduler=sched,
    )
    for tick in eng.run(speedup=0.0):
        builder.advance_to(tick.ts)
    builder.advance_to(1200)

    return sched.total_exfiltrated_bytes(), len(resp.actions_history)


def test_closed_loop_stops_exfiltration(tmp_path: Path) -> None:
    exfil_off, actions_off = _run_closed_loop(seed=7, response_on=False)
    audit_file = tmp_path / "audit.jsonl"
    exfil_on, actions_on = _run_closed_loop(seed=7, response_on=True, audit_path=audit_file)

    assert exfil_off > 100_000
    assert actions_off == 0
    assert actions_on > 0
    assert exfil_on < exfil_off * 0.25, f"Expected >=75% drop, got off={exfil_off} on={exfil_on}"
    assert audit_file.exists()
    assert len(audit_file.read_text(encoding="utf-8").strip().splitlines()) == actions_on


def test_guardrails_prevent_outage_and_protect_allowlist() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    state = NetworkState(now=0)
    resp = ResponseEngine.from_yaml(
        Path("configs/playbooks.yaml"),
        topology=topo,
        state=state,
        enabled=True,
    )

    workstations = topo.hosts_by_zone("user_lan")
    # Inject 200 false high-risk alerts including auth-01
    for i in range(200):
        host = "auth-01" if i % 10 == 0 else workstations[i % len(workstations)]
        alert = Alert(
            id=f"fake-{i}",
            ts=100 + (i // 5),
            host=host,
            risk=0.92,
            attack_type="credential_theft",
            anomaly=0.95,
            class_probs={"credential_theft": 0.9, "benign": 0.1},
            next_stage_probs={"exfiltration": 0.8},
            top_features=["injected false positive"],
        )
        resp.handle_alert(alert)

    max_isolated = int(len(topo.internal_hosts()) * resp.config.guardrails.max_isolated_share)
    assert state.isolated_count(140) <= max_isolated
    assert state.is_isolated("auth-01", 140) is False
    assert state.is_blocked("ws-01", "auth-01", 140) is False


def test_lateral_blocking_and_account_lock_playbooks() -> None:
    from src.core.events import Auth

    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    state = NetworkState(now=0)
    resp = ResponseEngine.from_yaml(
        Path("configs/playbooks.yaml"),
        topology=topo,
        state=state,
        enabled=True,
    )

    resp.handle_auth(Auth(ts=50, user="user-17", src="ws-05", dst="auth-01", success=False))
    lock_act = resp.handle_alert(
        Alert(
            id="al-lock",
            ts=60,
            host="ws-05",
            risk=0.60,
            attack_type="credential_theft",
            anomaly=0.6,
            next_stage_probs={"login": 0.75},
            top_features=["failed_logins"],
        )
    )
    assert lock_act is not None
    assert lock_act.action == "lock_account"
    assert lock_act.result == "applied"
    assert state.is_locked("user-17", 100) is True

    lat_act = resp.handle_alert(
        Alert(
            id="al-lat",
            ts=70,
            host="ws-06",
            risk=0.60,
            attack_type="credential_theft",
            anomaly=0.6,
            next_stage_probs={"lateral_movement": 0.75},
            top_features=["new_admin_login"],
        )
    )
    assert lat_act is not None
    assert lat_act.action == "block_lateral"
    assert lat_act.result == "applied"
    assert state.is_blocked("ws-06", "file-01", 100) is True
    assert state.is_blocked("ws-06", "auth-01", 100) is False
