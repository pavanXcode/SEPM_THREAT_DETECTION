"""In-process pub/sub EventBus for Sentinel Range."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

VALID_TOPICS: frozenset[str] = frozenset(
    {
        "flow",
        "auth",
        "dns",
        "label",
        "window",
        "alert",
        "prediction",
        "action",
        "state",
        "metric",
    }
)


class EventBus:
    """Synchronous, deterministic in-process pub/sub event bus."""

    def __init__(self, allowed_topics: frozenset[str] = VALID_TOPICS) -> None:
        self._allowed_topics = allowed_topics
        self._subscribers: dict[str, list[Callable[[Any], None]]] = defaultdict(list)

    def subscribe(self, topic: str, fn: Callable[[Any], None]) -> None:
        """Register a callback for ``topic``, preserving subscription order."""
        if topic not in self._allowed_topics:
            raise ValueError(f"Unknown topic '{topic}'. Allowed: {sorted(self._allowed_topics)}")
        if fn not in self._subscribers[topic]:
            self._subscribers[topic].append(fn)

    def unsubscribe(self, topic: str, fn: Callable[[Any], None]) -> None:
        """Remove a previously registered callback from ``topic``."""
        if topic in self._subscribers and fn in self._subscribers[topic]:
            self._subscribers[topic].remove(fn)

    def publish(self, topic: str, payload: Any) -> None:
        """Publish ``payload`` to all subscribers of ``topic`` in FIFO subscription order."""
        if topic not in self._allowed_topics:
            raise ValueError(f"Unknown topic '{topic}'. Allowed: {sorted(self._allowed_topics)}")
        for fn in list(self._subscribers.get(topic, ())):
            fn(payload)

    def clear(self, topic: str | None = None) -> None:
        """Clear subscribers for a specific topic or all topics."""
        if topic is None:
            self._subscribers.clear()
        else:
            self._subscribers.pop(topic, None)
