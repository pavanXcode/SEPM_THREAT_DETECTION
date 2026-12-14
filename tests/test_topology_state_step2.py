"""Unit tests for Step 2: Topology and NetworkState."""

from __future__ import annotations

from pathlib import Path

from src.core.state import NetworkState
from src.simulator.topology import NetworkTopology


def test_topology_db_reachability_and_counts() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))

    workstations = topo.hosts_by_zone("user_lan")
    assert len(workstations) == 40
    assert len(topo.hosts_by_zone("dmz")) == 2
    assert len(topo.hosts_by_zone("admin_subnet")) == 3

    assert topo.get_criticality("db-01") == 1.0
    assert topo.get_criticality("auth-01") == 0.9
    assert topo.get_criticality("ws-01") == 0.2

    # DB is reachable ONLY from web/app hosts
    assert topo.is_allowed("web-01", "db-01", 5432) is True
    for host in topo.all_hosts():
        if host != "web-01":
            assert topo.is_allowed(host, "db-01") is False, f"{host} must not reach db-01"


def test_network_state_expiry_and_blocking() -> None:
    state = NetworkState(now=100)

    state.isolate_host("ws-17", duration_s=60, now=100)
    state.lock_account("alice", duration_s=120, now=100)
    state.rate_limit("ws-05", duration_s=30, now=100)
    state.block_pair("ws-10", "ext-01", duration_s=45, now=100)

    assert state.is_isolated("ws-17", now=159) is True
    assert state.is_blocked("ws-17", "web-01", now=159) is True
    assert state.is_locked("alice", now=159) is True
    assert state.is_rate_limited("ws-05", now=129) is True
    assert state.is_blocked("ws-10", "ext-01", now=144) is True

    expired = state.advance_time(160)
    assert "isolate:ws-17" in expired
    assert "rate_limit:ws-05" in expired
    assert "block_pair:ws-10->ext-01" in expired
    assert state.is_isolated("ws-17", now=160) is False
    assert state.is_blocked("ws-17", "web-01", now=160) is False
    assert state.is_locked("alice", now=160) is True

    state.advance_time(220)
    assert state.is_locked("alice", now=220) is False
