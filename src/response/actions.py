"""Simulated network response actions mutating ``NetworkState`` only."""

from __future__ import annotations

from src.core.state import NetworkState


def rate_limit(state: NetworkState, host: str, duration_s: int, now: int) -> int:
    """Rate-limit outbound traffic from ``host`` until ``now + duration_s``."""
    return state.rate_limit(host, duration_s=duration_s, now=now)


def isolate_host(state: NetworkState, host: str, duration_s: int, now: int) -> int:
    """Isolate ``host`` from the simulated network until ``now + duration_s``."""
    return state.isolate_host(host, duration_s=duration_s, now=now)


def block_ip(state: NetworkState, host_or_ip: str, duration_s: int, now: int) -> int:
    """Block all simulated traffic to/from ``host_or_ip`` until ``now + duration_s``."""
    return state.block_ip(host_or_ip, duration_s=duration_s, now=now)


def block_lateral(
    state: NetworkState,
    src: str,
    targets: list[str],
    duration_s: int,
    now: int,
) -> int:
    """Block simulated lateral-movement pairs from ``src`` to ``targets``."""
    expires_at = now + duration_s
    for dst in targets:
        if dst != src:
            expires_at = state.block_pair(src, dst, duration_s=duration_s, now=now)
    return expires_at


def lock_account(state: NetworkState, user: str, duration_s: int, now: int) -> int:
    """Lock simulated user account ``user`` until ``now + duration_s``."""
    return state.lock_account(user, duration_s=duration_s, now=now)


def throttle_uploads(state: NetworkState, host: str, duration_s: int, now: int) -> int:
    """Throttle outbound upload bytes from ``host`` until ``now + duration_s``."""
    return state.throttle_uploads(host, duration_s=duration_s, now=now)


def restore(state: NetworkState, host: str) -> None:
    """Restore ``host`` by clearing active simulated restrictions."""
    state.restore(host)


def log_watch(state: NetworkState, host: str, duration_s: int, now: int) -> int:
    """Non-blocking watch action returning nominal expiry timestamp."""
    _ = (state, host)
    return now + duration_s
