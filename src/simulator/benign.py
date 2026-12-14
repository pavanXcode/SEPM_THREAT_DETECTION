"""Role-based benign enterprise traffic generator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.core.events import Auth, Dns, Flow
from src.core.state import NetworkState
from src.simulator.topology import NetworkTopology

DOMAINS_BY_ROLE: dict[str, tuple[str, ...]] = {
    "workstation": (
        "intranet.local",
        "mail.corp.local",
        "files.corp.local",
        "cdn.example.com",
        "updates.vendor.com",
        "docs.example.org",
    ),
    "web": ("auth.corp.local", "db.corp.local", "api.partner.com"),
    "file": ("backup.cloud.example", "updates.vendor.com"),
    "mail": ("mx1.example.net", "mx2.example.org"),
    "dmz": ("api.corp.local", "status.corp.local"),
    "admin": ("web.corp.local", "file.corp.local", "auth.corp.local"),
    "external": ("dmz1.corp.local", "dmz2.corp.local"),
}

USERS: tuple[str, ...] = tuple(f"user-{i:02d}" for i in range(1, 41))
AUTH_PORTS: frozenset[int] = frozenset({22, 88, 389, 445, 587, 636, 993})


@dataclass(frozen=True)
class RoleProfile:
    base_rate_per_sec: float
    mean_log_bytes_out: float
    sigma_log_bytes_out: float
    mean_log_bytes_in: float
    sigma_log_bytes_in: float
    mean_log_duration: float


ROLE_PROFILES: dict[str, RoleProfile] = {
    "workstation": RoleProfile(0.55, 7.2, 0.9, 8.1, 1.0, -0.5),
    "web": RoleProfile(0.12, 7.8, 0.8, 7.5, 0.8, -0.8),
    "dmz": RoleProfile(0.08, 7.4, 0.7, 7.9, 0.9, -0.7),
    "admin": RoleProfile(0.03, 7.0, 0.6, 7.4, 0.7, 0.2),
    "file": RoleProfile(0.03, 8.5, 1.0, 7.2, 0.7, 0.3),
    "mail": RoleProfile(0.04, 7.6, 0.8, 7.6, 0.8, -0.4),
    "external": RoleProfile(0.10, 7.0, 0.8, 8.2, 0.9, -0.6),
}


def hourly_activity_multiplier(ts: int) -> float:
    """Return diurnal multiplier with a strong 09:00-18:00 working-hours bump."""
    hour = (ts % 86400) // 3600
    if 9 <= hour < 18:
        if 11 <= hour <= 15:
            return 2.4
        return 1.9
    if 7 <= hour < 9 or 18 <= hour < 21:
        return 0.75
    return 0.25


class BenignTrafficGenerator:
    """Generates seeded benign flows, auth events, and DNS events."""

    def __init__(
        self,
        topology: NetworkTopology,
        noise_multiplier: float = 1.0,
    ) -> None:
        self.topology = topology
        self.noise_multiplier = noise_multiplier
        self._active_sources: list[str] = []
        self._source_weights: list[float] = []
        self._targets_by_src: dict[str, list[str]] = {}
        self._role_by_host: dict[str, str] = {}
        self._profile_by_host: dict[str, RoleProfile] = {}
        self._ports_by_pair: dict[tuple[str, str], list[int]] = {}
        self._workstations: list[str] = self.topology.hosts_by_zone("user_lan")

        for host in self.topology.all_hosts():
            targets = self.topology.reachable_hosts(host)
            if not targets:
                continue
            role = self.topology.get_role(host)
            profile = ROLE_PROFILES.get(role)
            if profile is None:
                continue
            self._active_sources.append(host)
            self._source_weights.append(profile.base_rate_per_sec)
            self._targets_by_src[host] = targets
            self._role_by_host[host] = role
            self._profile_by_host[host] = profile
            for dst in targets:
                self._ports_by_pair[(host, dst)] = self.topology.allowed_ports(host, dst)

        self._total_base_rate = float(sum(self._source_weights))
        weights_arr = np.array(self._source_weights, dtype=np.float64)
        probs = weights_arr / weights_arr.sum()
        self._source_cdf = np.cumsum(probs)
        self._source_cdf[-1] = 1.0

    def step(
        self,
        ts: int,
        rng: np.random.Generator,
        state: NetworkState,
    ) -> tuple[list[Flow], list[Auth], list[Dns], int]:
        """Generate 1 second of benign traffic. Returns (flows, auths, dns, suppressed_count)."""
        flows: list[Flow] = []
        auths: list[Auth] = []
        dns_events: list[Dns] = []
        suppressed = 0

        mult = hourly_activity_multiplier(ts) * self.noise_multiplier
        expected = self._total_base_rate * mult
        n_flows = int(rng.poisson(expected))

        sec_of_day = ts % 86400
        is_backup_window = 7200 <= sec_of_day < 7500
        is_update_window = 12600 <= sec_of_day < 12900

        if n_flows > 0:
            src_u = rng.random(n_flows)
            chosen_indices = np.searchsorted(self._source_cdf, src_u)
            rand_normals = rng.standard_normal((n_flows, 3))
            rand_u = rng.random((n_flows, 4))

            ws_domains = DOMAINS_BY_ROLE["workstation"]
            n_ws_domains = len(ws_domains)
            n_users = len(USERS)

            for i in range(n_flows):
                src = self._active_sources[int(chosen_indices[i])]
                targets = self._targets_by_src[src]
                dst = targets[int(rand_u[i, 0] * len(targets))]

                if state.is_blocked(src, dst, ts):
                    suppressed += 1
                    continue
                if state.is_rate_limited(src, ts) and rand_u[i, 1] < 0.75:
                    suppressed += 1
                    continue

                ports = self._ports_by_pair[(src, dst)]
                port = ports[int(rand_u[i, 1] * len(ports))]
                role = self._role_by_host[src]
                profile = self._profile_by_host[src]

                bytes_out = int(
                    math.exp(
                        profile.mean_log_bytes_out
                        + profile.sigma_log_bytes_out * float(rand_normals[i, 0])
                    )
                )
                bytes_in = int(
                    math.exp(
                        profile.mean_log_bytes_in
                        + profile.sigma_log_bytes_in * float(rand_normals[i, 1])
                    )
                )
                if state.is_upload_throttled(src, ts):
                    bytes_out = max(64, bytes_out // 10)
                duration = min(
                    60.0,
                    max(
                        0.01,
                        math.exp(profile.mean_log_duration + 0.7 * float(rand_normals[i, 2])),
                    ),
                )
                packets = max(2, (bytes_out + bytes_in) // 750 + 1)
                proto = "UDP" if port == 53 else "TCP"
                flags = "UDP" if proto == "UDP" else "PA"

                flows.append(
                    Flow.model_construct(
                        ts=ts,
                        src=src,
                        dst=dst,
                        dst_port=port,
                        proto=proto,
                        bytes_out=max(64, bytes_out),
                        bytes_in=max(64, bytes_in),
                        packets=packets,
                        duration=round(duration, 3),
                        flags=flags,
                    )
                )

                if role == "workstation" and rand_u[i, 2] < 0.35:
                    domain = ws_domains[int(rand_u[i, 3] * n_ws_domains)]
                    dns_events.append(Dns.model_construct(ts=ts, host=src, domain=domain))

                if port in AUTH_PORTS and rand_u[i, 2] < 0.4:
                    user = USERS[int(rand_u[i, 3] * n_users)]
                    auth_ok = bool((not state.is_locked(user, ts)) and (rand_u[i, 1] > 0.02))
                    auths.append(
                        Auth.model_construct(ts=ts, user=user, src=src, dst=dst, success=auth_ok)
                    )

        if is_backup_window and rng.random() < 0.3:
            src, dst = "file-01", "ext-01"
            if state.is_blocked(src, dst, ts):
                suppressed += 1
            else:
                flows.append(
                    Flow.model_construct(
                        ts=ts,
                        src=src,
                        dst=dst,
                        dst_port=443,
                        proto="TCP",
                        bytes_out=int(rng.integers(250_000, 750_000)),
                        bytes_in=4096,
                        packets=400,
                        duration=2.5,
                        flags="PA",
                    )
                )

        if is_update_window and rng.random() < 0.25 and self._workstations:
            src = self._workstations[int(rng.integers(0, len(self._workstations)))]
            dst = "ext-01"
            if state.is_blocked(src, dst, ts):
                suppressed += 1
            else:
                flows.append(
                    Flow.model_construct(
                        ts=ts,
                        src=src,
                        dst=dst,
                        dst_port=443,
                        proto="TCP",
                        bytes_out=2048,
                        bytes_in=int(rng.integers(150_000, 500_000)),
                        packets=300,
                        duration=1.8,
                        flags="PA",
                    )
                )

        return flows, auths, dns_events, suppressed
