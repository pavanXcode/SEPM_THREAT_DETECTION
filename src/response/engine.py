"""Playbook-driven automated response engine."""

from __future__ import annotations

from pathlib import Path

from src.core.bus import EventBus
from src.core.config import PlaybookRule, PlaybooksConfig, load_validated_config
from src.core.events import Action, Alert, Auth, Window
from src.core.state import NetworkState
from src.response import actions as act_lib
from src.response.audit import AuditLogger
from src.response.guardrails import Guardrails
from src.simulator.topology import NetworkTopology


class ResponseEngine:
    """Matches alerts to YAML playbooks, enforces guardrails, and updates NetworkState."""

    def __init__(
        self,
        config: PlaybooksConfig,
        topology: NetworkTopology,
        state: NetworkState,
        bus: EventBus | None = None,
        audit_logger: AuditLogger | None = None,
        enabled: bool = True,
    ) -> None:
        self.config = config
        self.topology = topology
        self.state = state
        self.bus = bus
        self.audit = audit_logger if audit_logger is not None else AuditLogger()
        self.enabled = enabled
        self.guardrails = Guardrails(config.guardrails, topology)
        self._playbooks = sorted(config.playbooks, key=lambda p: p.priority, reverse=True)
        self._action_seq = 0
        self._host_risk: dict[str, float] = {}
        self._active_rollback_thresholds: dict[str, float] = {}
        self._host_last_user: dict[str, str] = {}
        self._host_failed_user: dict[str, str] = {}
        self.actions_history: list[Action] = []

    def handle_auth(self, auth: Auth) -> None:
        """Track recent/failed user accounts per source host for account-lock playbooks."""
        self._host_last_user[auth.src] = auth.user
        if not auth.success:
            self._host_failed_user[auth.src] = auth.user

    def _resolve_target_user(self, host: str) -> str:
        if host in self._host_failed_user:
            return self._host_failed_user[host]
        if host in self._host_last_user:
            return self._host_last_user[host]
        if host.startswith("ws-") and host[3:].isdigit():
            return f"user-{int(host[3:]):02d}"
        return host

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        topology: NetworkTopology,
        state: NetworkState,
        bus: EventBus | None = None,
        audit_path: Path | None = None,
        enabled: bool = True,
    ) -> ResponseEngine:
        cfg = load_validated_config(path, PlaybooksConfig)
        return cls(
            config=cfg,
            topology=topology,
            state=state,
            bus=bus,
            audit_logger=AuditLogger(audit_path),
            enabled=enabled,
        )

    def _match_playbook(self, alert: Alert) -> PlaybookRule | None:
        role = (
            self.topology.get_role(alert.host)
            if alert.host in self.topology.graph
            else "workstation"
        )
        crit = self.topology.get_criticality(alert.host)
        top_next = (
            max(alert.next_stage_probs.items(), key=lambda kv: kv[1])[0]
            if alert.next_stage_probs
            else None
        )

        for pb in self._playbooks:
            if not (pb.min_risk <= alert.risk <= pb.max_risk):
                continue
            if crit < pb.min_criticality:
                continue
            if pb.role is not None and pb.role != role:
                continue
            if pb.attack_type is not None and pb.attack_type != alert.attack_type:
                continue
            if pb.predicted_stage is not None and pb.predicted_stage != top_next:
                continue
            return pb
        return None

    def handle_alert(self, alert: Alert) -> Action | None:
        """Process an ``Alert``, run guardrails, apply containment, and publish ``Action``."""
        self._host_risk[alert.host] = alert.risk
        if not self.enabled:
            return None

        pb = self._match_playbook(alert)
        if pb is None:
            return None

        decision = self.guardrails.check(
            host=alert.host,
            action=pb.action,
            rule_name=pb.name,
            cooldown_s=pb.cooldown_s,
            requires_approval=pb.requires_approval,
            ts=alert.ts,
            state=self.state,
        )

        self._action_seq += 1
        expires_at = alert.ts + pb.duration_s
        if not decision.allowed:
            result = "queued" if decision.queued_for_approval else "blocked_by_guardrail"
            action = Action(
                id=f"act-{self._action_seq:05d}",
                ts=alert.ts,
                host_or_target=alert.host,
                action=pb.action,
                reason_alert_id=alert.id,
                expires_at=alert.ts,
                reversible=True,
                guardrail_notes=decision.reason,
                result=result,
            )
            self.audit.log(
                ts=alert.ts,
                host=alert.host,
                risk=alert.risk,
                top_features=alert.top_features,
                rule=pb.name,
                action=pb.action,
                result=result,
                guardrail_notes=decision.reason,
            )
            self.actions_history.append(action)
            if self.bus is not None:
                self.bus.publish("action", action)
            return action

        # Apply action to simulated NetworkState
        target_label = alert.host
        if pb.action == "rate_limit":
            expires_at = act_lib.rate_limit(self.state, alert.host, pb.duration_s, alert.ts)
        elif pb.action == "isolate_host":
            expires_at = act_lib.isolate_host(self.state, alert.host, pb.duration_s, alert.ts)
        elif pb.action == "block_ip":
            expires_at = act_lib.block_ip(self.state, alert.host, pb.duration_s, alert.ts)
        elif pb.action == "block_lateral":
            targets = [
                h
                for h in self.topology.internal_hosts()
                if h != alert.host and h not in self.guardrails._allowlist
            ]
            expires_at = act_lib.block_lateral(
                self.state, alert.host, targets, pb.duration_s, alert.ts
            )
        elif pb.action == "lock_account":
            target_user = self._resolve_target_user(alert.host)
            expires_at = act_lib.lock_account(self.state, target_user, pb.duration_s, alert.ts)
            target_label = f"{alert.host}:{target_user}"
        elif pb.action == "throttle_uploads":
            expires_at = act_lib.throttle_uploads(self.state, alert.host, pb.duration_s, alert.ts)
        elif pb.action == "log_watch":
            expires_at = act_lib.log_watch(self.state, alert.host, pb.duration_s, alert.ts)

        self.guardrails.record_applied(alert.host, pb.action, pb.name, alert.ts)
        if pb.action != "log_watch":
            self._active_rollback_thresholds[alert.host] = pb.rollback_below_risk

        action = Action(
            id=f"act-{self._action_seq:05d}",
            ts=alert.ts,
            host_or_target=target_label,
            action=pb.action,
            reason_alert_id=alert.id,
            expires_at=expires_at,
            reversible=True,
            guardrail_notes=decision.reason,
            result="applied",
        )
        self.audit.log(
            ts=alert.ts,
            host=alert.host,
            risk=alert.risk,
            top_features=alert.top_features,
            rule=pb.name,
            action=pb.action,
            result="applied",
            guardrail_notes=decision.reason,
        )
        self.actions_history.append(action)
        if self.bus is not None:
            self.bus.publish("action", action)
            self.bus.publish("state", self.state.snapshot(alert.ts))
        return action

    def handle_window(self, window: Window) -> None:
        """Decay risk for quiet hosts and trigger automatic rollback if risk drops."""
        if not self.enabled:
            return
        ts = window.t_start + window.width_s
        if window.host in self._active_rollback_thresholds:
            # Exponential decay when a host produces a window without an immediate high-risk alert
            self._host_risk[window.host] = self._host_risk.get(window.host, 0.0) * 0.65
            thresh = self._active_rollback_thresholds[window.host]
            has_blocked_pair = any(
                s == window.host and ts < exp for (s, _), exp in self.state.blocked_pairs.items()
            )
            if self._host_risk[window.host] < thresh and (
                self.state.is_isolated(window.host, ts)
                or self.state.is_rate_limited(window.host, ts)
                or has_blocked_pair
            ):
                act_lib.restore(self.state, window.host)
                del self._active_rollback_thresholds[window.host]
                self._action_seq += 1
                rb = Action(
                    id=f"act-{self._action_seq:05d}",
                    ts=ts,
                    host_or_target=window.host,
                    action="restore",
                    reason_alert_id="rollback",
                    expires_at=ts,
                    reversible=True,
                    guardrail_notes=f"risk_dropped_below_{thresh}",
                    result="applied",
                )
                self.audit.log(
                    ts=ts,
                    host=window.host,
                    risk=round(self._host_risk[window.host], 4),
                    top_features=[],
                    rule="auto_rollback",
                    action="restore",
                    result="applied",
                    guardrail_notes=rb.guardrail_notes,
                )
                self.actions_history.append(rb)
                if self.bus is not None:
                    self.bus.publish("action", rb)
                    self.bus.publish("state", self.state.snapshot(ts))
