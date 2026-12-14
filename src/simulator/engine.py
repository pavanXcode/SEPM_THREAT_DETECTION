"""Tick-based synthetic network simulator engine."""

from __future__ import annotations

import argparse
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.core.bus import EventBus
from src.core.config import CampaignsConfig, compute_config_hash, load_validated_config
from src.core.events import Auth, Dns, Flow, Label
from src.core.state import NetworkState
from src.simulator.benign import BenignTrafficGenerator
from src.simulator.campaigns import CampaignScheduler
from src.simulator.topology import NetworkTopology
from src.simulator.writers import write_run_artifacts


@dataclass
class TickResult:
    ts: int
    flows: list[Flow] = field(default_factory=list)
    auths: list[Auth] = field(default_factory=list)
    dns: list[Dns] = field(default_factory=list)
    labels: list[Label] = field(default_factory=list)
    benign_suppressed: int = 0
    expired_actions: list[str] = field(default_factory=list)


class SimulatorEngine:
    """Deterministic 1-second tick loop simulator."""

    def __init__(
        self,
        topology: NetworkTopology,
        seed: int,
        duration_s: int = 86400,
        start_ts: int = 0,
        noise_multiplier: float = 1.0,
        state: NetworkState | None = None,
        bus: EventBus | None = None,
        campaign_scheduler: Any | None = None,
    ) -> None:
        self.topology = topology
        self.seed = seed
        self.duration_s = duration_s
        self.start_ts = start_ts
        self.ts = start_ts
        self.rng = np.random.default_rng(seed)
        self.state = state if state is not None else NetworkState(now=start_ts)
        self.bus = bus
        self.benign = BenignTrafficGenerator(topology, noise_multiplier=noise_multiplier)
        self.campaign_scheduler = campaign_scheduler
        self.total_benign_suppressed = 0

    def step(self) -> TickResult:
        """Advance simulated time by 1 second and emit all events for this tick."""
        expired = self.state.advance_time(self.ts)
        flows, auths, dns_events, suppressed = self.benign.step(self.ts, self.rng, self.state)
        self.total_benign_suppressed += suppressed

        labels: list[Label] = []
        if self.campaign_scheduler is not None:
            c_flows, c_auths, c_dns, c_labels = self.campaign_scheduler.step(
                self.ts, self.rng, self.state
            )
            flows.extend(c_flows)
            auths.extend(c_auths)
            dns_events.extend(c_dns)
            labels.extend(c_labels)

        if self.bus is not None:
            for f in flows:
                self.bus.publish("flow", f)
            for a in auths:
                self.bus.publish("auth", a)
            for d in dns_events:
                self.bus.publish("dns", d)
            for lbl in labels:
                self.bus.publish("label", lbl)

        res = TickResult(
            ts=self.ts,
            flows=flows,
            auths=auths,
            dns=dns_events,
            labels=labels,
            benign_suppressed=suppressed,
            expired_actions=expired,
        )
        self.ts += 1
        return res

    def run(self, speedup: float = 0.0) -> Iterator[TickResult]:
        """Yield one ``TickResult`` per simulated second, optionally paced by ``speedup``."""
        end_ts = self.start_ts + self.duration_s
        while self.ts < end_ts:
            t0 = time.perf_counter()
            yield self.step()
            if speedup > 0.0:
                target = 1.0 / speedup
                elapsed = time.perf_counter() - t0
                if elapsed < target:
                    time.sleep(target - elapsed)

    def run_batch(self) -> tuple[list[Flow], list[Auth], list[Dns], list[Label]]:
        """Run the full simulation without sleeping and return all emitted records."""
        all_flows: list[Flow] = []
        all_auths: list[Auth] = []
        all_dns: list[Dns] = []
        all_labels: list[Label] = []
        for tick in self.run(speedup=0.0):
            all_flows.extend(tick.flows)
            all_auths.extend(tick.auths)
            all_dns.extend(tick.dns)
            all_labels.extend(tick.labels)
        return all_flows, all_auths, all_dns, all_labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Sentinel Range batch simulation.")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--duration", type=int, default=86400)
    parser.add_argument("--difficulty", type=str, default="medium")
    parser.add_argument("--campaigns", nargs="*", default=["credential_theft", "ransomware"])
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    topo = NetworkTopology.from_yaml(args.config_dir / "topology.yaml")
    camp_cfg = load_validated_config(args.config_dir / "campaigns.yaml", CampaignsConfig)
    camp_rng = np.random.default_rng(args.seed + 1000)
    scheduler = CampaignScheduler(
        config=camp_cfg,
        topology=topo,
        campaign_types=args.campaigns,
        difficulty=args.difficulty,
        rng=camp_rng,
        start_ts=0,
        duration_s=args.duration,
    )
    noise_mult = camp_cfg.difficulties[args.difficulty].noise
    engine = SimulatorEngine(
        topology=topo,
        seed=args.seed,
        duration_s=args.duration,
        noise_multiplier=noise_mult,
        campaign_scheduler=scheduler,
    )
    flows, auths, dns_events, labels = engine.run_batch()
    out_dir = args.out_dir or Path("data") / "runs" / f"seed_{args.seed}"
    write_run_artifacts(
        out_dir=out_dir,
        flows=flows,
        auths=auths,
        dns_events=dns_events,
        labels=labels,
        metadata={
            "seed": args.seed,
            "duration_s": args.duration,
            "difficulty": args.difficulty,
            "campaigns": args.campaigns,
            "config_hash": compute_config_hash(args.config_dir),
            "flow_count": len(flows),
            "auth_count": len(auths),
            "dns_count": len(dns_events),
            "label_count": len(labels),
        },
    )
    print(f"Wrote {len(flows)} flows and {len(labels)} labels to {out_dir}")


if __name__ == "__main__":
    main()
