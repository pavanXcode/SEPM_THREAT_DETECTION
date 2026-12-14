"""Mutable simulated NetworkState with simulated-time expiry handling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class NetworkState:
    """Tracks active containment actions in the simulated network."""

    now: int = 0
    isolated_hosts: dict[str, int] = field(default_factory=dict)
    blocked_pairs: dict[tuple[str, str], int] = field(default_factory=dict)
    blocked_ips: dict[str, int] = field(default_factory=dict)
    locked_accounts: dict[str, int] = field(default_factory=dict)
    rate_limited_hosts: dict[str, int] = field(default_factory=dict)
    throttled_upload_hosts: dict[str, int] = field(default_factory=dict)

    def advance_time(self, now: int) -> list[str]:
        """Advance simulated clock to ``now`` and expire any elapsed state entries."""
        self.now = now
        expired: list[str] = []

        for host, exp in list(self.isolated_hosts.items()):
            if now >= exp:
                del self.isolated_hosts[host]
                expired.append(f"isolate:{host}")

        for pair, exp in list(self.blocked_pairs.items()):
            if now >= exp:
                del self.blocked_pairs[pair]
                expired.append(f"block_pair:{pair[0]}->{pair[1]}")

        for host, exp in list(self.blocked_ips.items()):
            if now >= exp:
                del self.blocked_ips[host]
                expired.append(f"block_ip:{host}")

        for user, exp in list(self.locked_accounts.items()):
            if now >= exp:
                del self.locked_accounts[user]
                expired.append(f"lock_account:{user}")

        for host, exp in list(self.rate_limited_hosts.items()):
            if now >= exp:
                del self.rate_limited_hosts[host]
                expired.append(f"rate_limit:{host}")

        for host, exp in list(self.throttled_upload_hosts.items()):
            if now >= exp:
                del self.throttled_upload_hosts[host]
                expired.append(f"throttle_uploads:{host}")

        return expired

    def _effective_now(self, now: int | None) -> int:
        return self.now if now is None else now

    def isolate_host(self, host: str, duration_s: int, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.isolated_hosts[host] = max(self.isolated_hosts.get(host, 0), expires_at)
        return self.isolated_hosts[host]

    def block_pair(self, src: str, dst: str, duration_s: int, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.blocked_pairs[(src, dst)] = max(self.blocked_pairs.get((src, dst), 0), expires_at)
        return self.blocked_pairs[(src, dst)]

    def block_ip(self, host_or_ip: str, duration_s: int, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.blocked_ips[host_or_ip] = max(self.blocked_ips.get(host_or_ip, 0), expires_at)
        return self.blocked_ips[host_or_ip]

    def lock_account(self, user: str, duration_s: int, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.locked_accounts[user] = max(self.locked_accounts.get(user, 0), expires_at)
        return self.locked_accounts[user]

    def rate_limit(self, host: str, duration_s: int = 300, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.rate_limited_hosts[host] = max(self.rate_limited_hosts.get(host, 0), expires_at)
        return self.rate_limited_hosts[host]

    def throttle_uploads(self, host: str, duration_s: int = 300, now: int | None = None) -> int:
        t = self._effective_now(now)
        expires_at = t + duration_s
        self.throttled_upload_hosts[host] = max(
            self.throttled_upload_hosts.get(host, 0), expires_at
        )
        return self.throttled_upload_hosts[host]

    def restore(self, host: str) -> None:
        """Immediately remove all host-level restrictions on ``host``."""
        self.isolated_hosts.pop(host, None)
        self.blocked_ips.pop(host, None)
        self.rate_limited_hosts.pop(host, None)
        self.throttled_upload_hosts.pop(host, None)
        for pair in [p for p in self.blocked_pairs if p[0] == host or p[1] == host]:
            del self.blocked_pairs[pair]

    def is_isolated(self, host: str, now: int | None = None) -> bool:
        t = self._effective_now(now)
        exp = self.isolated_hosts.get(host)
        return exp is not None and t < exp

    def is_blocked(self, src: str, dst: str, now: int | None = None) -> bool:
        t = self._effective_now(now)
        if self.is_isolated(src, t) or self.is_isolated(dst, t):
            return True
        if (exp_src := self.blocked_ips.get(src)) is not None and t < exp_src:
            return True
        if (exp_dst := self.blocked_ips.get(dst)) is not None and t < exp_dst:
            return True
        exp_pair = self.blocked_pairs.get((src, dst))
        return exp_pair is not None and t < exp_pair

    def is_locked(self, user: str, now: int | None = None) -> bool:
        t = self._effective_now(now)
        exp = self.locked_accounts.get(user)
        return exp is not None and t < exp

    def is_rate_limited(self, host: str, now: int | None = None) -> bool:
        t = self._effective_now(now)
        exp = self.rate_limited_hosts.get(host)
        return exp is not None and t < exp

    def is_upload_throttled(self, host: str, now: int | None = None) -> bool:
        t = self._effective_now(now)
        exp = self.throttled_upload_hosts.get(host)
        return exp is not None and t < exp

    def isolated_count(self, now: int | None = None) -> int:
        t = self._effective_now(now)
        return sum(1 for exp in self.isolated_hosts.values() if t < exp)

    def snapshot(self, now: int | None = None) -> dict[str, Any]:
        t = self._effective_now(now)
        return {
            "now": t,
            "isolated_hosts": {h: e for h, e in self.isolated_hosts.items() if t < e},
            "blocked_pairs": [
                {"src": s, "dst": d, "expires_at": e}
                for (s, d), e in self.blocked_pairs.items()
                if t < e
            ],
            "blocked_ips": {h: e for h, e in self.blocked_ips.items() if t < e},
            "locked_accounts": {u: e for u, e in self.locked_accounts.items() if t < e},
            "rate_limited_hosts": {h: e for h, e in self.rate_limited_hosts.items() if t < e},
            "throttled_upload_hosts": {
                h: e for h, e in self.throttled_upload_hosts.items() if t < e
            },
        }
