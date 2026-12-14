"""WebSocket connection manager and EventBus envelope broadcaster."""

from __future__ import annotations

import asyncio
import json
from collections import Counter, deque
from typing import Any

from fastapi import WebSocket

from src.core.events import Action, Alert, Flow, Label


class WebSocketHub:
    """Buffers EventBus events into envelopes and broadcasts them to WS clients."""

    def __init__(self, max_history: int = 500) -> None:
        self._clients: set[WebSocket] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self.recent_envelopes: deque[dict[str, Any]] = deque(maxlen=max_history)
        self._current_t: int = 0

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    def emit(self, msg_type: str, t: int, data: Any) -> None:
        """Thread-safe / sync-safe enqueue of a WebSocket envelope."""
        self._current_t = max(self._current_t, t)
        envelope = {"t": t, "type": msg_type, "data": data}
        self.recent_envelopes.append(envelope)
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._queue.put_nowait, envelope)
        else:
            self._queue.put_nowait(envelope)

    def on_alert(self, alert: Alert) -> None:
        self.emit("alert", alert.ts, alert.to_dict())

    def on_action(self, action: Action) -> None:
        self.emit("action", action.ts, action.to_dict())

    def on_prediction(self, pred: dict[str, Any]) -> None:
        self.emit("prediction", int(pred.get("ts", self._current_t)), pred)

    def on_state(self, snapshot: dict[str, Any]) -> None:
        self.emit("state", int(snapshot.get("now", self._current_t)), snapshot)

    def on_metric(self, metric: dict[str, Any]) -> None:
        self.emit("metric", int(metric.get("t", self._current_t)), metric)

    def on_label(self, label: Label) -> None:
        self.emit("ground_truth", label.ts, label.to_dict())

    async def broadcast_envelope(self, envelope: dict[str, Any]) -> None:
        if not self._clients:
            return
        text = json.dumps(envelope)
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    async def drain_loop(self) -> None:
        """Background task draining queued envelopes to all connected WS clients."""
        while True:
            env = await self._queue.get()
            await self.broadcast_envelope(env)

    async def flush_now(self) -> None:
        """Immediately flush all queued envelopes (useful for tests and clean shutdown)."""
        while not self._queue.empty():
            env = self._queue.get_nowait()
            await self.broadcast_envelope(env)


def summarize_tick_flows(
    ts: int,
    flows: list[Flow],
    topology_zones: dict[str, str],
) -> dict[str, Any]:
    """Batch per-tick flows into zone counts, top talkers, and active edge sample."""
    zone_counts: Counter[str] = Counter()
    talker_bytes: Counter[str] = Counter()
    active_edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str]] = set()

    for f in flows:
        zone_counts[topology_zones.get(f.src, "unknown")] += 1
        talker_bytes[f.src] += f.bytes_out
        edge = (f.src, f.dst)
        if edge not in seen_edges and len(active_edges) < 16:
            seen_edges.add(edge)
            active_edges.append({"src": f.src, "dst": f.dst, "port": f.dst_port})

    return {
        "flow_count": len(flows),
        "zone_counts": dict(zone_counts),
        "top_talkers": [
            {"host": h, "bytes_out": b} for h, b in talker_bytes.most_common(5)
        ],
        "active_edges": active_edges,
    }
