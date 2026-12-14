"""Pure feature-group functions for per-host behavioral windows."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.core.events import Auth, Flow
from src.simulator.topology import NetworkTopology

ROLE_TO_CODE: dict[str, float] = {
    "workstation": 0.0,
    "web": 1.0,
    "db": 2.0,
    "file": 3.0,
    "mail": 4.0,
    "auth": 5.0,
    "dmz": 6.0,
    "admin": 7.0,
    "external": 8.0,
}


def fan_out_features(
    flows: list[Flow],
    seen_dsts: set[str],
) -> dict[str, float]:
    """Compute destination and port fan-out metrics."""
    if not flows:
        return {
            "flow_count": 0.0,
            "distinct_dsts": 0.0,
            "distinct_ports": 0.0,
            "new_dsts": 0.0,
        }
    dsts = {f.dst for f in flows}
    ports = {f.dst_port for f in flows}
    new_dsts = len(dsts - seen_dsts)
    return {
        "flow_count": float(len(flows)),
        "distinct_dsts": float(len(dsts)),
        "distinct_ports": float(len(ports)),
        "new_dsts": float(new_dsts),
    }


def volume_features(flows: list[Flow], t_start: int, width_s: int) -> dict[str, float]:
    """Compute byte volume, out/in ratio, and upload trend."""
    if not flows:
        return {
            "bytes_out_sum": 0.0,
            "bytes_in_sum": 0.0,
            "out_in_ratio": 1.0,
            "bytes_out_max": 0.0,
            "upload_rate_trend": 0.0,
        }
    b_out = sum(f.bytes_out for f in flows)
    b_in = sum(f.bytes_in for f in flows)
    b_max = max(f.bytes_out for f in flows)
    mid = t_start + width_s / 2.0
    first_half = sum(f.bytes_out for f in flows if f.ts < mid)
    second_half = b_out - first_half
    trend = (second_half - first_half) / max(1.0, float(b_out))
    return {
        "bytes_out_sum": float(b_out),
        "bytes_in_sum": float(b_in),
        "out_in_ratio": float(b_out) / max(1.0, float(b_in)),
        "bytes_out_max": float(b_max),
        "upload_rate_trend": float(trend),
    }


def timing_features(flows: list[Flow], t_start: int, width_s: int) -> dict[str, float]:
    """Compute inter-arrival mean/variance and 1s-binned periodicity autocorrelation."""
    if len(flows) < 2:
        return {
            "iat_mean": float(width_s),
            "iat_var": 0.0,
            "periodicity_score": 0.0,
        }
    ts_sorted = sorted(f.ts for f in flows)
    iats = np.diff(np.array(ts_sorted, dtype=np.float64))
    iat_mean = float(np.mean(iats))
    iat_var = float(np.var(iats))

    # Binned 1-second activity vector for periodicity autocorrelation (lags 2..30s)
    vec = np.zeros(width_s, dtype=np.float64)
    for t in ts_sorted:
        idx = t - t_start
        if 0 <= idx < width_s:
            vec[idx] += 1.0

    periodicity = 0.0
    std = float(np.std(vec))
    if std > 1e-9 and len(ts_sorted) >= 4:
        centered = vec - float(np.mean(vec))
        denom = float(np.dot(centered, centered))
        if denom > 1e-9:
            max_lag = min(30, width_s // 2)
            best = 0.0
            for lag in range(2, max_lag + 1):
                ac = float(np.dot(centered[:-lag], centered[lag:])) / denom
                if ac > best:
                    best = ac
            periodicity = max(0.0, min(1.0, best))

    return {
        "iat_mean": iat_mean,
        "iat_var": iat_var,
        "periodicity_score": periodicity,
    }


def auth_features(auths: list[Auth], host_role: str) -> dict[str, float]:
    """Compute authentication failure/success and lateral-movement indicators."""
    if not auths:
        return {
            "failed_logins": 0.0,
            "success_logins": 0.0,
            "auth_fail_ratio": 0.0,
            "success_after_failures": 0.0,
            "new_admin_login": 0.0,
        }
    ordered = sorted(auths, key=lambda a: a.ts)
    failed = sum(1 for a in ordered if not a.success)
    success = len(ordered) - failed
    seen_fail = False
    succ_after_fail = 0.0
    new_admin = 0.0
    for a in ordered:
        if not a.success:
            seen_fail = True
        else:
            if seen_fail:
                succ_after_fail = 1.0
            if host_role == "workstation" and (
                a.dst.startswith("admin") or a.dst == "web-01" or a.dst.startswith("ws-")
            ):
                new_admin = 1.0

    return {
        "failed_logins": float(failed),
        "success_logins": float(success),
        "auth_fail_ratio": float(failed) / float(len(ordered)),
        "success_after_failures": succ_after_fail,
        "new_admin_login": new_admin,
    }


def context_features(
    t_end: int,
    host_role: str,
    flow_count: int,
    baseline_mean: float,
) -> dict[str, float]:
    """Compute time-of-day, role, and deviation from host baseline."""
    hour = float((t_end % 86400) // 3600)
    role_code = ROLE_TO_CODE.get(host_role, -1.0)
    deviation = (float(flow_count) - baseline_mean) / max(1.0, baseline_mean)
    return {
        "hour_of_day": hour,
        "role_code": role_code,
        "baseline_deviation": float(deviation),
    }


def graph_features(
    flows: list[Flow],
    host: str,
    topology: NetworkTopology,
    seen_edges: set[tuple[str, str]],
) -> dict[str, float]:
    """Compute graph-degree, new-edge, and cross-zone edge features."""
    if not flows:
        return {
            "out_degree": 0.0,
            "new_edges": 0.0,
            "cross_zone_edges": 0.0,
        }
    src_zone = topology.get_zone(host) if host in topology.graph else "unknown"
    edges = {(f.src, f.dst) for f in flows}
    new_edges = len(edges - seen_edges)
    cross_zone = sum(
        1
        for _, dst in edges
        if dst in topology.graph and topology.get_zone(dst) != src_zone
    )
    return {
        "out_degree": float(len(edges)),
        "new_edges": float(new_edges),
        "cross_zone_edges": float(cross_zone),
    }


def extract_all_features(
    host: str,
    t_start: int,
    width_s: int,
    flows: list[Flow],
    auths: list[Auth],
    topology: NetworkTopology,
    seen_dsts: set[str],
    seen_edges: set[tuple[str, str]],
    baseline_mean: float,
) -> dict[str, float]:
    """Combine all 6 pure feature groups into one flat dict."""
    role = topology.get_role(host) if host in topology.graph else "workstation"
    feats: dict[str, float] = {}
    feats.update(fan_out_features(flows, seen_dsts))
    feats.update(volume_features(flows, t_start, width_s))
    feats.update(timing_features(flows, t_start, width_s))
    feats.update(auth_features(auths, role))
    feats.update(context_features(t_start + width_s, role, len(flows), baseline_mean))
    feats.update(graph_features(flows, host, topology, seen_edges))
    return feats


def feature_names() -> list[str]:
    """Return ordered list of feature names produced by ``extract_all_features``."""
    dummy: dict[str, Any] = {}
    dummy.update(fan_out_features([], set()))
    dummy.update(volume_features([], 0, 60))
    dummy.update(timing_features([], 0, 60))
    dummy.update(auth_features([], "workstation"))
    dummy.update(context_features(60, "workstation", 0, 1.0))
    return list(dummy.keys()) + ["out_degree", "new_edges", "cross_zone_edges"]
