"""Safety guardrails for automated containment actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from src.core.config import GuardrailsConfig
from src.core.state import NetworkState
from src.simulator.topology import NetworkTopology

DISRUPTIVE_ACTIONS: frozenset[str] = frozenset(
    {
        "isolate_host",
        "block_ip",
        "block_lateral",
        "rate_limit",
        "throttle_uploads",
        "lock_account",
    }
)


@dataclass(frozen=True)
class GuardrailDecision:
    allowed: bool
    reason: str
    queued_for_approval: bool = False


class Guardrails:
    """Enforces allowlist, rate caps, isolation share caps, and cooldowns."""

    def __init__(self, config: GuardrailsConfig, topology: NetworkTopology) -> None:
        self.config = config
        self.topology = topology
        self._allowlist: set[str] = set(config.allowlist_hosts) | set(
            topology.config.allowlist_hosts
        )
        for h in topology.all_hosts():
            if topology.get_role(h) in ("auth", "dns"):
                self._allowlist.add(h)
        self._recent_action_ts: deque[int] = deque()
        self._last_rule_ts: dict[tuple[str, str], int] = {}
        self._total_internal = max(1, len(topology.internal_hosts()))

    def check(
        self,
        host: str,
        action: str,
        rule_name: str,
        cooldown_s: int,
        requires_approval: bool,
        ts: int,
        state: NetworkState,
    ) -> GuardrailDecision:
        """Evaluate whether ``action`` on ``host`` is permitted by safety guardrails."""
        if action in DISRUPTIVE_ACTIONS and host in self._allowlist:
            return GuardrailDecision(False, f"blocked_by_allowlist:{host}")

        if requires_approval and self.config.approval_mode_for_critical:
            return GuardrailDecision(
                False, "queued_for_human_approval", queued_for_approval=True
            )

        last = self._last_rule_ts.get((host, rule_name))
        if last is not None and (ts - last) < cooldown_s:
            return GuardrailDecision(False, f"cooldown_active:{ts - last}s<{cooldown_s}s")

        if action in DISRUPTIVE_ACTIONS:
            while self._recent_action_ts and (ts - self._recent_action_ts[0]) >= 60:
                self._recent_action_ts.popleft()
            if len(self._recent_action_ts) >= self.config.max_actions_per_minute:
                return GuardrailDecision(False, "actions_per_minute_cap_reached")

        if action == "isolate_host" and not state.is_isolated(host, ts):
            current_isolated = state.isolated_count(ts)
            if (current_isolated + 1) / self._total_internal > self.config.max_isolated_share:
                return GuardrailDecision(False, "max_isolated_share_reached")

        return GuardrailDecision(True, "ok")

    def record_applied(self, host: str, action: str, rule_name: str, ts: int) -> None:
        self._last_rule_ts[(host, rule_name)] = ts
        if action in DISRUPTIVE_ACTIONS:
            self._recent_action_ts.append(ts)
