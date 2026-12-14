"""Per-host stage history tracker and rule-based transition predictor."""

from __future__ import annotations

from collections import defaultdict


class StageTracker:
    """Tracks recent detected stages per host and predicts next-stage probabilities."""

    def __init__(
        self,
        transitions: dict[str, dict[str, float]],
        max_history: int = 8,
    ) -> None:
        self.transitions = transitions
        self.max_history = max_history
        self._history: dict[str, list[str]] = defaultdict(list)

    def record(self, host: str, stage: str) -> list[str]:
        """Record a detected stage for ``host`` and return its recent sequence."""
        seq = self._history[host]
        if not seq or seq[-1] != stage:
            seq.append(stage)
            if len(seq) > self.max_history:
                del seq[0]
        return list(seq)

    def history(self, host: str) -> list[str]:
        return list(self._history.get(host, []))

    def predict_next(self, host: str, current_stage: str | None = None) -> dict[str, float]:
        """Return next-stage probability distribution from the transition table."""
        stage = current_stage
        if stage is None and self._history.get(host):
            stage = self._history[host][-1]
        if stage is None:
            return {"none": 1.0}
        probs = self.transitions.get(stage)
        if not probs:
            return {"none": 1.0}
        return dict(probs)
