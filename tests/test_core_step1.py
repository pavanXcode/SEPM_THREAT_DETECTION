"""Unit tests for Step 1: contracts, config loader, and EventBus."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.core.bus import EventBus
from src.core.config import (
    ConfigValidationError,
    ThresholdsConfig,
    TopologyConfig,
    compute_config_hash,
    load_validated_config,
)
from src.core.events import (
    LABEL_COLUMNS,
    Action,
    Alert,
    Auth,
    Dns,
    Flow,
    Label,
    Window,
)


def test_contracts_json_serialization_and_frozen() -> None:
    flow = Flow(
        ts=100,
        src="ws-01",
        dst="web-01",
        dst_port=443,
        proto="TCP",
        bytes_out=1200,
        bytes_in=3400,
        packets=12,
        duration=0.45,
        flags="PA",
    )
    auth = Auth(ts=101, user="alice", src="ws-01", dst="auth-01", success=True)
    dns = Dns(ts=102, host="ws-01", domain="intranet.local")
    label = Label(
        ts=103,
        campaign_id="camp-1",
        stage="recon",
        attacker_host="ws-17",
        victim_host="db-01",
    )
    window = Window(host="ws-01", t_start=60, width_s=60, features={"distinct_ports": 3.0})
    alert = Alert(
        id="al-1",
        ts=120,
        host="ws-17",
        risk=0.81,
        attack_type="credential_theft",
        anomaly=0.9,
        class_probs={"credential_theft": 0.85, "benign": 0.15},
        next_stage_probs={"brute_force": 0.62, "none": 0.38},
        top_features=["35 distinct ports in 1 minute"],
    )
    action = Action(
        id="act-1",
        ts=121,
        host_or_target="ws-17",
        action="rate_limit",
        reason_alert_id="al-1",
        expires_at=421,
        reversible=True,
        guardrail_notes="ok",
        result="applied",
    )

    for obj in (flow, auth, dns, label, window, alert, action):
        raw_json = obj.to_json()
        parsed = json.loads(raw_json)
        assert isinstance(parsed, dict)
        rebuilt = type(obj).model_validate_json(raw_json)
        assert rebuilt == obj

    with pytest.raises(ValidationError):
        flow.bytes_out = 999  # type: ignore[misc]

    assert {"campaign_id", "stage", "is_attack", "scenario", "attacker_host", "victim_host"} <= (
        LABEL_COLUMNS
    )


def test_event_bus_delivery_order_and_topics() -> None:
    bus = EventBus()
    received: list[tuple[str, int]] = []

    bus.subscribe("flow", lambda p: received.append(("sub1", p)))
    bus.subscribe("flow", lambda p: received.append(("sub2", p)))
    bus.subscribe("alert", lambda p: received.append(("alert_sub", p)))

    bus.publish("flow", 1)
    bus.publish("flow", 2)
    bus.publish("alert", 99)

    assert received == [
        ("sub1", 1),
        ("sub2", 1),
        ("sub1", 2),
        ("sub2", 2),
        ("alert_sub", 99),
    ]

    with pytest.raises(ValueError, match="Unknown topic"):
        bus.publish("nonexistent", {})


def test_config_loader_validation_errors(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(ConfigValidationError, match="not found"):
        load_validated_config(missing, ThresholdsConfig)

    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("rules: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="Invalid YAML"):
        load_validated_config(bad_yaml, ThresholdsConfig)

    bad_schema = tmp_path / "bad_schema.yaml"
    bad_schema.write_text(
        "zones:\n  - name: lan\n    role: workstation\n    count: 0\n    criticality: 0.2\n"
        "    prefix: ws\nallowed_connections: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigValidationError, match="Schema validation failed"):
        load_validated_config(bad_schema, TopologyConfig)

    valid_dir = tmp_path / "valid_cfg"
    valid_dir.mkdir()
    valid = valid_dir / "thresholds.yaml"
    valid.write_text("detector: rules\nalert_risk_threshold: 0.4\n", encoding="utf-8")
    cfg = load_validated_config(valid, ThresholdsConfig)
    assert cfg.detector == "rules"
    assert cfg.alert_risk_threshold == 0.4
    assert len(compute_config_hash(valid_dir)) == 16
