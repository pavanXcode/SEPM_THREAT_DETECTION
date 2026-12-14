"""Incremental streaming window builder with identical batch replay."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

from src.core.bus import EventBus
from src.core.events import Auth, Dns, Flow, Window
from src.features.groups import extract_all_features
from src.simulator.topology import NetworkTopology


class StreamingWindowBuilder:
    """Maintains per-host deques and emits 1-minute and 5-minute Window events."""

    def __init__(
        self,
        topology: NetworkTopology,
        bus: EventBus | None = None,
        emit_interval_s: int = 60,
    ) -> None:
        self.topology = topology
        self.bus = bus
        self.emit_interval_s = emit_interval_s
        self._flows: dict[str, deque[Flow]] = defaultdict(deque)
        self._auths: dict[str, deque[Auth]] = defaultdict(deque)
        self._seen_dsts: dict[str, set[str]] = defaultdict(set)
        self._seen_edges: dict[str, set[tuple[str, str]]] = defaultdict(set)
        self._baseline_ewma: dict[str, float] = defaultdict(lambda: 1.0)
        self._next_emit_ts: int | None = None

    def on_flow(self, flow: Flow) -> None:
        self._flows[flow.src].append(flow)

    def on_auth(self, auth: Auth) -> None:
        self._auths[auth.src].append(auth)

    def on_dns(self, dns: Dns) -> None:
        # DNS events are retained for future enrichment; no-op in current feature set.
        _ = dns

    def advance_to(self, ts: int) -> list[Window]:
        """Advance window clock to ``ts`` and emit any completed 60s/300s windows."""
        if self._next_emit_ts is None:
            self._next_emit_ts = ((ts // self.emit_interval_s) + 1) * self.emit_interval_s

        emitted: list[Window] = []
        while ts >= self._next_emit_ts:
            t_end = self._next_emit_ts
            emitted.extend(self._emit_at(t_end))
            self._next_emit_ts += self.emit_interval_s
        return emitted

    def _prune(self, host: str, min_ts: int) -> None:
        fq = self._flows[host]
        while fq and fq[0].ts < min_ts:
            fq.popleft()
        aq = self._auths[host]
        while aq and aq[0].ts < min_ts:
            aq.popleft()

    def _emit_at(self, t_end: int) -> list[Window]:
        emitted: list[Window] = []
        active_hosts = sorted(set(self._flows.keys()) | set(self._auths.keys()))
        for host in active_hosts:
            self._prune(host, t_end - 300)
            fq = self._flows[host]
            aq = self._auths[host]
            if not fq and not aq:
                continue

            for width_s in (60, 300):
                t_start = t_end - width_s
                w_flows = [f for f in fq if t_start <= f.ts < t_end]
                w_auths = [a for a in aq if t_start <= a.ts < t_end]
                if not w_flows and not w_auths:
                    continue
                feats = extract_all_features(
                    host=host,
                    t_start=t_start,
                    width_s=width_s,
                    flows=w_flows,
                    auths=w_auths,
                    topology=self.topology,
                    seen_dsts=self._seen_dsts[host],
                    seen_edges=self._seen_edges[host],
                    baseline_mean=self._baseline_ewma[host],
                )
                win = Window(
                    host=host,
                    t_start=t_start,
                    width_s=width_s,
                    features=feats,
                )
                emitted.append(win)
                if self.bus is not None:
                    self.bus.publish("window", win)

            # Update host history after computing both 60s and 300s features for this tick
            recent_flows = [f for f in fq if t_end - 60 <= f.ts < t_end]
            for f in recent_flows:
                self._seen_dsts[host].add(f.dst)
                self._seen_edges[host].add((f.src, f.dst))
            prev = self._baseline_ewma[host]
            self._baseline_ewma[host] = 0.9 * prev + 0.1 * float(len(recent_flows))

        return emitted


def replay_events_through_builder(
    flows: list[Flow],
    auths: list[Auth],
    topology: NetworkTopology,
    emit_interval_s: int = 60,
) -> list[Window]:
    """Replay sorted event lists through ``StreamingWindowBuilder`` in batch mode."""
    builder = StreamingWindowBuilder(topology=topology, emit_interval_s=emit_interval_s)
    flows_sorted = sorted(flows, key=lambda f: f.ts)
    auths_sorted = sorted(auths, key=lambda a: a.ts)

    fi, ai = 0, 0
    nf, na = len(flows_sorted), len(auths_sorted)
    if nf == 0 and na == 0:
        return []

    max_ts = max(
        flows_sorted[-1].ts if nf else 0,
        auths_sorted[-1].ts if na else 0,
    )
    min_ts = min(
        flows_sorted[0].ts if nf else max_ts,
        auths_sorted[0].ts if na else max_ts,
    )
    builder._next_emit_ts = ((min_ts // emit_interval_s) + 1) * emit_interval_s

    windows: list[Window] = []
    while fi < nf or ai < na:
        next_f = flows_sorted[fi].ts if fi < nf else max_ts + 1
        next_a = auths_sorted[ai].ts if ai < na else max_ts + 1
        cur_ts = min(next_f, next_a)
        windows.extend(builder.advance_to(cur_ts))
        while fi < nf and flows_sorted[fi].ts == cur_ts:
            builder.on_flow(flows_sorted[fi])
            fi += 1
        while ai < na and auths_sorted[ai].ts == cur_ts:
            builder.on_auth(auths_sorted[ai])
            ai += 1

    final_emit = ((max_ts // emit_interval_s) + 1) * emit_interval_s
    windows.extend(builder.advance_to(final_emit))
    return windows


def build_windows_from_parquet(
    run_dir: Path,
    topology: NetworkTopology,
    emit_interval_s: int = 60,
) -> list[Window]:
    """Load flows and auth from Parquet in ``run_dir`` and replay through the builder."""
    flows_df = pd.read_parquet(run_dir / "flows.parquet")
    auth_df = pd.read_parquet(run_dir / "auth.parquet")

    flows = [Flow.model_construct(**row) for row in flows_df.to_dict(orient="records")]
    auths = [Auth.model_construct(**row) for row in auth_df.to_dict(orient="records")]
    return replay_events_through_builder(flows, auths, topology, emit_interval_s=emit_interval_s)
