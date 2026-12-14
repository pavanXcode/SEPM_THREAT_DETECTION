"""Unit tests for Step 4: Attack campaigns and ground-truth labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.simulator.campaigns import CampaignScheduler
from src.simulator.engine import SimulatorEngine
from src.simulator.topology import NetworkTopology


def test_credential_theft_and_ransomware_stage_order_and_labels() -> None:
    topo = NetworkTopology.from_yaml(Path("configs/topology.yaml"))
    rng = np.random.default_rng(7)
    scheduler = CampaignScheduler.from_yaml(
        Path("configs/campaigns.yaml"),
        topology=topo,
        campaign_types=["credential_theft", "ransomware"],
        difficulty="medium",
        rng=rng,
        start_ts=0,
        duration_s=3600,
    )
    eng = SimulatorEngine(
        topology=topo,
        seed=7,
        duration_s=3600,
        campaign_scheduler=scheduler,
    )
    flows, auths, dns_events, labels = eng.run_batch()

    assert len(flows) > 0
    assert len(labels) > 0

    by_campaign: dict[str, list[str]] = {}
    for lbl in labels:
        lst = by_campaign.setdefault(lbl.campaign_id, [])
        if not lst or lst[-1] != lbl.stage:
            lst.append(lbl.stage)

    assert by_campaign["credential_theft-1"] == [
        "recon",
        "brute_force",
        "login",
        "lateral_movement",
        "exfiltration",
    ]
    assert by_campaign["ransomware-2"] == [
        "phishing_click",
        "beacon",
        "lateral_movement",
        "mass_file_access",
    ]

    # Attack traffic is visible on attacker host without overwhelming total traffic
    attacker = scheduler.instances[0].attacker_host
    attacker_flows = sum(1 for f in flows if f.src == attacker)
    assert 0.01 < attacker_flows / len(flows) < 0.6
