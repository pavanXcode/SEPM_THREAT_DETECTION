"""Scripted multi-stage attack campaigns and scheduler."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.core.config import CampaignsConfig, load_validated_config
from src.core.events import Auth, Dns, Flow, Label
from src.core.state import NetworkState
from src.simulator.topology import NetworkTopology


@dataclass
class StageInstance:
    name: str
    start_ts: int
    end_ts: int
    emitter: Callable[
        [int, np.random.Generator, NetworkState, CampaignInstance],
        tuple[list[Flow], list[Auth], list[Dns]],
    ]


@dataclass
class CampaignInstance:
    campaign_id: str
    campaign_type: str
    attacker_host: str
    victim_host: str
    target_user: str
    external_host: str
    stages: list[StageInstance] = field(default_factory=list)
    evasion: bool = False
    speed: float = 1.0
    exfiltrated_bytes: int = 0

    def active_stage(self, ts: int) -> StageInstance | None:
        for st in self.stages:
            if st.start_ts <= ts < st.end_ts:
                return st
        return None


def _emit_recon(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    flows: list[Flow] = []
    if state.is_isolated(camp.attacker_host, ts):
        return flows, [], []

    n_probes = max(1, int(round(3 * camp.speed)))
    if camp.evasion:
        n_probes = 1
    targets = ["web-01", "file-01", "auth-01", "mail-01"]
    for _ in range(n_probes):
        dst = targets[int(rng.integers(0, len(targets)))]
        if state.is_blocked(camp.attacker_host, dst, ts):
            continue
        if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75:
            continue
        port = int(rng.integers(20, 1024))
        flows.append(
            Flow.model_construct(
                ts=ts,
                src=camp.attacker_host,
                dst=dst,
                dst_port=port,
                proto="TCP",
                bytes_out=64 if not camp.evasion else 800,
                bytes_in=64,
                packets=2,
                duration=0.05,
                flags="S",
            )
        )
    return flows, [], []


def _emit_brute_force(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    flows: list[Flow] = []
    auths: list[Auth] = []
    dst = "auth-01"
    if state.is_blocked(camp.attacker_host, dst, ts):
        return flows, auths, []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.8:
        return flows, auths, []

    attempts = max(1, int(round(2 * camp.speed)))
    if camp.evasion:
        attempts = 1 if (ts % 3 == 0) else 0
    for _ in range(attempts):
        flows.append(
            Flow.model_construct(
                ts=ts,
                src=camp.attacker_host,
                dst=dst,
                dst_port=389,
                proto="TCP",
                bytes_out=320,
                bytes_in=240,
                packets=4,
                duration=0.12,
                flags="PA",
            )
        )
        auths.append(
            Auth.model_construct(
                ts=ts,
                user=camp.target_user,
                src=camp.attacker_host,
                dst=dst,
                success=False,
            )
        )
    return flows, auths, []


def _emit_login(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = "auth-01"
    if state.is_blocked(camp.attacker_host, dst, ts) or state.is_locked(camp.target_user, ts):
        return [], [], []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.85:
        return [], [], []
    if ts % 5 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=dst,
        dst_port=389,
        proto="TCP",
        bytes_out=512,
        bytes_in=768,
        packets=6,
        duration=0.25,
        flags="PA",
    )
    auth = Auth.model_construct(
        ts=ts,
        user=camp.target_user,
        src=camp.attacker_host,
        dst=dst,
        success=True,
    )
    return [flow], [auth], []


def _emit_lateral_movement(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    flows: list[Flow] = []
    auths: list[Auth] = []
    if state.is_isolated(camp.attacker_host, ts) or state.is_locked(camp.target_user, ts):
        return flows, auths, []

    targets = ["file-01", "web-01", "admin-01", "ws-02", "ws-03"]
    if ts % 2 == 0:
        dst = targets[int(rng.integers(0, len(targets)))]
        if not state.is_blocked(camp.attacker_host, dst, ts) and not (
            state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75
        ):
            port = 445 if camp.campaign_type == "ransomware" else 22
            flows.append(
                Flow.model_construct(
                    ts=ts,
                    src=camp.attacker_host,
                    dst=dst,
                    dst_port=port,
                    proto="TCP",
                    bytes_out=1800,
                    bytes_in=2400,
                    packets=14,
                    duration=0.8,
                    flags="PA",
                )
            )
            auths.append(
                Auth.model_construct(
                    ts=ts,
                    user=camp.target_user,
                    src=camp.attacker_host,
                    dst=dst,
                    success=True,
                )
            )
    return flows, auths, []


def _emit_exfiltration(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = camp.external_host
    if state.is_blocked(camp.attacker_host, dst, ts) or state.is_isolated(camp.attacker_host, ts):
        return [], [], []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75:
        return [], [], []

    bytes_out = int(rng.integers(120_000, 320_000)) if not camp.evasion else int(
        rng.integers(12_000, 28_000)
    )
    if state.is_upload_throttled(camp.attacker_host, ts):
        bytes_out = max(512, bytes_out // 10)
    camp.exfiltrated_bytes += bytes_out

    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=dst,
        dst_port=443,
        proto="TCP",
        bytes_out=bytes_out,
        bytes_in=1024,
        packets=max(20, bytes_out // 1200),
        duration=1.6,
        flags="PA",
    )
    return [flow], [], []


def _emit_phishing_click(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    if state.is_blocked(camp.attacker_host, camp.external_host, ts):
        return [], [], []
    if ts % 5 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=camp.external_host,
        dst_port=443,
        proto="TCP",
        bytes_out=950,
        bytes_in=14_500,
        packets=16,
        duration=0.7,
        flags="PA",
    )
    dns = Dns.model_construct(ts=ts, host=camp.attacker_host, domain="invoice-verify.example")
    return [flow], [], [dns]


def _emit_beacon(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    if state.is_blocked(camp.attacker_host, camp.external_host, ts):
        return [], [], []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75:
        return [], [], []
    # Strictly periodic 10-second beacon for timing autocorrelation
    if ts % 10 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=camp.external_host,
        dst_port=443,
        proto="TCP",
        bytes_out=256,
        bytes_in=512,
        packets=4,
        duration=0.15,
        flags="PA",
    )
    return [flow], [], []


def _emit_mass_file_access(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = "file-01"
    if state.is_blocked(camp.attacker_host, dst, ts):
        return [], [], []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=dst,
        dst_port=445,
        proto="TCP",
        bytes_out=2048,
        bytes_in=int(rng.integers(180_000, 420_000)),
        packets=220,
        duration=1.1,
        flags="PA",
    )
    return [flow], [], []


def _emit_normal_access(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    if state.is_blocked(camp.attacker_host, "file-01", ts) or ts % 6 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst="file-01",
        dst_port=445,
        proto="TCP",
        bytes_out=1024,
        bytes_in=12_000,
        packets=12,
        duration=0.4,
        flags="PA",
    )
    return [flow], [], []


def _emit_staging(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    if state.is_blocked(camp.attacker_host, "file-01", ts) or ts % 2 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst="file-01",
        dst_port=445,
        proto="TCP",
        bytes_out=1536,
        bytes_in=int(rng.integers(45_000, 95_000)),
        packets=65,
        duration=0.7,
        flags="PA",
    )
    return [flow], [], []


def _emit_slow_upload(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = camp.external_host
    if state.is_blocked(camp.attacker_host, dst, ts) or state.is_isolated(camp.attacker_host, ts):
        return [], [], []
    if state.is_rate_limited(camp.attacker_host, ts) and rng.random() < 0.75:
        return [], [], []
    if ts % 2 != 0:
        return [], [], []
    bytes_out = int(rng.integers(32_000, 68_000)) if not camp.evasion else int(
        rng.integers(14_000, 26_000)
    )
    if state.is_upload_throttled(camp.attacker_host, ts):
        bytes_out = max(512, bytes_out // 10)
    camp.exfiltrated_bytes += bytes_out
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=dst,
        dst_port=443,
        proto="TCP",
        bytes_out=bytes_out,
        bytes_in=512,
        packets=max(10, bytes_out // 1200),
        duration=1.2,
        flags="PA",
    )
    return [flow], [], []


def _emit_probe(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = "dmz-01"
    if state.is_blocked(camp.attacker_host, dst, ts) or ts % 2 != 0:
        return [], [], []
    flow = Flow.model_construct(
        ts=ts,
        src=camp.attacker_host,
        dst=dst,
        dst_port=int(rng.choice([80, 443, 8080, 8443])),
        proto="TCP",
        bytes_out=128,
        bytes_in=128,
        packets=2,
        duration=0.04,
        flags="S",
    )
    return [flow], [], []


def _emit_flood(
    ts: int,
    rng: np.random.Generator,
    state: NetworkState,
    camp: CampaignInstance,
) -> tuple[list[Flow], list[Auth], list[Dns]]:
    dst = "dmz-01"
    if state.is_blocked(camp.attacker_host, dst, ts) or state.is_isolated(camp.attacker_host, ts):
        return [], [], []
    n_burst = max(2, int(round(6 * camp.speed)))
    if state.is_rate_limited(camp.attacker_host, ts):
        n_burst = 1
    flows = [
        Flow.model_construct(
            ts=ts,
            src=camp.attacker_host,
            dst=dst,
            dst_port=443,
            proto="TCP",
            bytes_out=1024,
            bytes_in=256,
            packets=8,
            duration=0.05,
            flags="S",
        )
        for _ in range(n_burst)
    ]
    return flows, [], []


STAGE_EMITTERS = {
    "recon": _emit_recon,
    "brute_force": _emit_brute_force,
    "login": _emit_login,
    "lateral_movement": _emit_lateral_movement,
    "exfiltration": _emit_exfiltration,
    "phishing_click": _emit_phishing_click,
    "beacon": _emit_beacon,
    "mass_file_access": _emit_mass_file_access,
    "normal_access": _emit_normal_access,
    "staging": _emit_staging,
    "slow_upload": _emit_slow_upload,
    "probe": _emit_probe,
    "flood": _emit_flood,
}


class CampaignScheduler:
    """Schedules and executes multi-stage attack campaigns in simulated time."""

    def __init__(
        self,
        config: CampaignsConfig,
        topology: NetworkTopology,
        campaign_types: list[str],
        difficulty: str,
        rng: np.random.Generator,
        start_ts: int = 0,
        duration_s: int = 3600,
    ) -> None:
        self.config = config
        self.topology = topology
        self.difficulty_cfg = config.difficulties[difficulty]
        self.instances: list[CampaignInstance] = []
        self._build_instances(campaign_types, rng, start_ts, duration_s)

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        topology: NetworkTopology,
        campaign_types: list[str],
        difficulty: str,
        rng: np.random.Generator,
        start_ts: int = 0,
        duration_s: int = 3600,
    ) -> CampaignScheduler:
        cfg = load_validated_config(path, CampaignsConfig)
        return cls(
            config=cfg,
            topology=topology,
            campaign_types=campaign_types,
            difficulty=difficulty,
            rng=rng,
            start_ts=start_ts,
            duration_s=duration_s,
        )

    def _build_instances(
        self,
        campaign_types: list[str],
        rng: np.random.Generator,
        start_ts: int,
        duration_s: int,
    ) -> None:
        workstations = self.topology.hosts_by_zone("user_lan")
        externals = self.topology.hosts_by_zone("external")
        n_camps = max(1, len(campaign_types))
        slot = max(300, duration_s // (n_camps + 1))

        for idx, ctype in enumerate(campaign_types):
            if ctype not in self.config.campaigns:
                raise ValueError(f"Unknown campaign type: {ctype}")
            spec = self.config.campaigns[ctype]
            if ctype == "ddos":
                attacker = externals[0]
                victim = "dmz-01"
            else:
                attacker = workstations[int(rng.integers(0, len(workstations)))]
                victim = "db-01" if ctype == "credential_theft" else "file-01"
            ext_host = externals[min(idx + 1, len(externals) - 1)]
            target_user = f"user-{int(rng.integers(1, 41)):02d}"

            if self.difficulty_cfg.overlap and idx > 0:
                cursor = start_ts + 90
            else:
                cursor = start_ts + max(30, min(120 + idx * slot, duration_s - 450))

            stages: list[StageInstance] = []
            for st_spec in spec["stages"]:
                lo = max(10, int(st_spec["min_duration_s"] / self.difficulty_cfg.speed))
                hi = max(lo + 1, int(st_spec["max_duration_s"] / self.difficulty_cfg.speed))
                dur = int(rng.integers(lo, hi + 1))
                emitter = STAGE_EMITTERS[st_spec["name"]]
                stages.append(
                    StageInstance(
                        name=st_spec["name"],
                        start_ts=cursor,
                        end_ts=cursor + dur,
                        emitter=emitter,
                    )
                )
                cursor += dur

            self.instances.append(
                CampaignInstance(
                    campaign_id=f"{ctype}-{idx + 1}",
                    campaign_type=ctype,
                    attacker_host=attacker,
                    victim_host=victim,
                    target_user=target_user,
                    external_host=ext_host,
                    stages=stages,
                    evasion=self.difficulty_cfg.evasion,
                    speed=self.difficulty_cfg.speed,
                )
            )

    def step(
        self,
        ts: int,
        rng: np.random.Generator,
        state: NetworkState,
    ) -> tuple[list[Flow], list[Auth], list[Dns], list[Label]]:
        flows: list[Flow] = []
        auths: list[Auth] = []
        dns_events: list[Dns] = []
        labels: list[Label] = []

        for camp in self.instances:
            st = camp.active_stage(ts)
            if st is None:
                continue
            c_flows, c_auths, c_dns = st.emitter(ts, rng, state, camp)
            if c_flows or c_auths or c_dns:
                flows.extend(c_flows)
                auths.extend(c_auths)
                dns_events.extend(c_dns)
                labels.append(
                    Label.model_construct(
                        ts=ts,
                        campaign_id=camp.campaign_id,
                        stage=st.name,
                        attacker_host=camp.attacker_host,
                        victim_host=camp.victim_host,
                    )
                )

        return flows, auths, dns_events, labels

    def total_exfiltrated_bytes(self) -> int:
        return sum(c.exfiltrated_bytes for c in self.instances)
