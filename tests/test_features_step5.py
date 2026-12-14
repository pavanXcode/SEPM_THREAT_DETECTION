"""Unit tests for Step 5: Feature groups, streaming vs batch parity, and leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.core.events import Auth, Flow, Window
from src.features.dataset import (
    LabelLeakageError,
    assert_no_label_leakage,
    windows_to_dataframe,
)
from src.features.groups import (
    auth_features,
    context_features,
    fan_out_features,
    graph_features,
    timing_features,
    volume_features,
)
from src.features.windows import StreamingWindowBuilder, build_windows_from_parquet
from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts


def test_feature_groups_on_handmade_flows() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    flows = [
        Flow(
            ts=10,
            src="ws-01",
            dst="web-01",
            dst_port=443,
            proto="TCP",
            bytes_out=1000,
            bytes_in=2000,
            packets=5,
            duration=0.2,
            flags="PA",
        ),
        Flow(
            ts=20,
            src="ws-01",
            dst="ext-01",
            dst_port=80,
            proto="TCP",
            bytes_out=3000,
            bytes_in=500,
            packets=8,
            duration=0.4,
            flags="PA",
        ),
        Flow(
            ts=30,
            src="ws-01",
            dst="ext-01",
            dst_port=443,
            proto="TCP",
            bytes_out=4000,
            bytes_in=500,
            packets=10,
            duration=0.5,
            flags="PA",
        ),
        Flow(
            ts=40,
            src="ws-01",
            dst="ext-01",
            dst_port=443,
            proto="TCP",
            bytes_out=4000,
            bytes_in=500,
            packets=10,
            duration=0.5,
            flags="PA",
        ),
    ]
    fo = fan_out_features(flows, seen_dsts={"web-01"})
    assert fo["distinct_dsts"] == 2.0
    assert fo["distinct_ports"] == 2.0
    assert fo["new_dsts"] == 1.0

    vol = volume_features(flows, t_start=0, width_s=60)
    assert vol["bytes_out_sum"] == 12000.0
    assert vol["bytes_in_sum"] == 3500.0
    assert vol["upload_rate_trend"] > 0.0

    tim = timing_features(flows, t_start=0, width_s=60)
    assert tim["iat_mean"] == pytest.approx(10.0)
    assert tim["iat_var"] == pytest.approx(0.0)
    assert tim["periodicity_score"] > 0.5

    auths = [
        Auth(ts=12, user="u1", src="ws-01", dst="auth-01", success=False),
        Auth(ts=15, user="u1", src="ws-01", dst="auth-01", success=True),
    ]
    au = auth_features(auths, host_role="workstation")
    assert au["failed_logins"] == 1.0
    assert au["success_after_failures"] == 1.0

    ctx = context_features(
        t_end=3600 * 10, host_role="workstation", flow_count=4, baseline_mean=2.0
    )
    assert ctx["hour_of_day"] == 10.0
    assert ctx["baseline_deviation"] == pytest.approx(1.0)

    gr = graph_features(flows, host="ws-01", topology=topo, seen_edges={("ws-01", "web-01")})
    assert gr["out_degree"] == 2.0
    assert gr["new_edges"] == 1.0
    assert gr["cross_zone_edges"] == 2.0


def test_streaming_and_batch_windows_identical(tmp_path: Path) -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    rng = np.random.default_rng(7)
    sched = CampaignScheduler.from_yaml(
        Path("configs/campaigns.yaml"),
        topology=topo,
        campaign_types=["credential_theft"],
        difficulty="medium",
        rng=rng,
        start_ts=0,
        duration_s=600,
    )
    eng = SimulatorEngine(topology=topo, seed=7, duration_s=600, campaign_scheduler=sched)

    builder = StreamingWindowBuilder(topology=topo, emit_interval_s=60)
    stream_windows: list[Window] = []
    all_flows = []
    all_auths = []
    all_dns = []
    all_labels = []

    for tick in eng.run(speedup=0.0):
        stream_windows.extend(builder.advance_to(tick.ts))
        for f in tick.flows:
            builder.on_flow(f)
            all_flows.append(f)
        for a in tick.auths:
            builder.on_auth(a)
            all_auths.append(a)
        all_dns.extend(tick.dns)
        all_labels.extend(tick.labels)
    stream_windows.extend(builder.advance_to(600))

    run_dir = write_run_artifacts(
        tmp_path / "run7", all_flows, all_auths, all_dns, all_labels, {"seed": 7}
    )
    batch_windows = build_windows_from_parquet(run_dir, topo, emit_interval_s=60)

    assert len(stream_windows) == len(batch_windows)
    for sw, bw in zip(stream_windows, batch_windows, strict=True):
        assert sw.host == bw.host
        assert sw.t_start == bw.t_start
        assert sw.width_s == bw.width_s
        for k, v in sw.features.items():
            assert bw.features[k] == pytest.approx(v, abs=1e-9)


def test_label_leakage_check_rejects_forbidden_columns() -> None:
    for col in ("campaign_id", "stage", "is_attack", "scenario", "attacker_host", "victim_host"):
        with pytest.raises(LabelLeakageError):
            assert_no_label_leakage(["distinct_ports", col])

    bad_window = Window(host="ws-01", t_start=0, width_s=60, features={"is_attack": 1.0})
    with pytest.raises(LabelLeakageError):
        windows_to_dataframe([bad_window])
