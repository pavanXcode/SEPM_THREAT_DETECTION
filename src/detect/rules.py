"""Rule-based behavioral detector and Detector interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.core.bus import EventBus
from src.core.config import ThresholdsConfig, load_validated_config
from src.core.events import Alert, Window
from src.detect.stage_tracker import StageTracker
from src.features.dataset import assert_no_label_leakage
from src.simulator.topology import NetworkTopology


class BaseDetector(ABC):
    """Common interface for RulesDetector, MLDetector, and EnsembleDetector."""

    @abstractmethod
    def score(self, window: Window) -> Alert | None:
        """Evaluate a ``Window`` and return an ``Alert`` if thresholded, else ``None``."""


class RulesDetector(BaseDetector):
    """Threshold-based detector configured via ``configs/thresholds.yaml``."""

    def __init__(
        self,
        config: ThresholdsConfig,
        topology: NetworkTopology,
        bus: EventBus | None = None,
    ) -> None:
        self.config = config
        self.topology = topology
        self.bus = bus
        self.tracker = StageTracker(config.stage_transitions)
        self._alert_seq = 0

    @classmethod
    def from_yaml(
        cls,
        path: Path,
        topology: NetworkTopology,
        bus: EventBus | None = None,
    ) -> RulesDetector:
        cfg = load_validated_config(path, ThresholdsConfig)
        return cls(config=cfg, topology=topology, bus=bus)

    def handle_window(self, window: Window) -> Alert | None:
        """EventBus callback for ``window`` events."""
        alert = self.score(window)
        if alert is not None and self.bus is not None:
            self.bus.publish("alert", alert)
            self.bus.publish(
                "prediction",
                {
                    "ts": alert.ts,
                    "host": alert.host,
                    "current_stage": alert.top_features[0] if alert.top_features else "",
                    "next_stage_probs": alert.next_stage_probs,
                },
            )
        return alert

    def score(self, window: Window) -> Alert | None:
        # Enforce zero label leakage at detector boundary
        assert_no_label_leakage(window.features.keys())

        # Use 60s windows primarily for fast detection; 300s catches slow beacons/uploads
        f = window.features
        rules = self.config.rules
        horizon = "1 minute" if window.width_s == 60 else "5 minutes"
        role = (
            self.topology.get_role(window.host)
            if window.host in self.topology.graph
            else "workstation"
        )

        reasons: list[str] = []
        matched_stage: str | None = None
        attack_type = "benign"
        severity = 0.0

        distinct_ports = f.get("distinct_ports", 0.0)
        failed_logins = f.get("failed_logins", 0.0)
        bytes_out = f.get("bytes_out_sum", 0.0)
        bytes_in = f.get("bytes_in_sum", 0.0)
        periodicity = f.get("periodicity_score", 0.0)
        flow_count = f.get("flow_count", 0.0)
        new_admin = f.get("new_admin_login", 0.0)

        if distinct_ports >= rules.get("distinct_ports_recon", 15.0):
            matched_stage = "recon"
            attack_type = "credential_theft"
            severity = max(severity, min(1.0, 0.55 + (distinct_ports - 15.0) / 40.0))
            reasons.append(f"{int(distinct_ports)} distinct ports in {horizon}")

        if failed_logins >= rules.get("failed_logins_brute_force", 10.0):
            matched_stage = "brute_force"
            attack_type = "credential_theft"
            severity = max(severity, min(1.0, 0.70 + (failed_logins - 10.0) / 50.0))
            reasons.append(f"{int(failed_logins)} failed logins in {horizon}")

        if new_admin >= rules.get("new_admin_login", 1.0):
            matched_stage = "lateral_movement"
            attack_type = "credential_theft"
            severity = max(severity, 0.78)
            reasons.append(f"New admin/server login path from {window.host}")

        if (
            bytes_out >= rules.get("bytes_out_exfil", 450000.0)
            and role != "file"
        ):
            matched_stage = "exfiltration"
            attack_type = "credential_theft"
            severity = max(severity, min(1.0, 0.85 + bytes_out / 5_000_000.0))
            mb = bytes_out / 1_000_000.0
            reasons.append(f"{mb:.2f} MB outbound upload in {horizon}")

        if (
            periodicity >= rules.get("periodicity_beacon", 0.55)
            and flow_count >= rules.get("min_beacon_flows", 5.0)
        ):
            if matched_stage is None:
                matched_stage = "beacon"
                attack_type = "ransomware"
            severity = max(severity, min(1.0, 0.65 + 0.3 * periodicity))
            reasons.append(f"Periodic outbound beacon (score {periodicity:.2f})")

        if bytes_in >= rules.get("bytes_in_mass_read", 1500000.0) and role == "workstation":
            matched_stage = "mass_file_access"
            attack_type = "ransomware"
            severity = max(severity, 0.85)
            mb_in = bytes_in / 1_000_000.0
            reasons.append(f"{mb_in:.2f} MB file reads in {horizon}")

        if flow_count >= rules.get("flow_count_ddos", 80.0) and role in ("external", "dmz"):
            matched_stage = "flood"
            attack_type = "ddos"
            severity = max(severity, 0.88)
            reasons.append(f"{int(flow_count)} flows spike in {horizon}")

        if matched_stage is None or not reasons:
            return None

        crit = self.topology.get_criticality(window.host)
        risk = min(1.0, severity * (0.75 + 0.25 * crit))
        if risk < self.config.alert_risk_threshold:
            return None

        self.tracker.record(window.host, matched_stage)
        next_probs = self.tracker.predict_next(window.host, matched_stage)
        self._alert_seq += 1

        class_probs = {
            attack_type: round(min(0.95, severity), 3),
            "benign": round(max(0.05, 1.0 - min(0.95, severity)), 3),
        }

        return Alert(
            id=f"al-{self._alert_seq:05d}",
            ts=window.t_start + window.width_s,
            host=window.host,
            risk=round(risk, 4),
            attack_type=attack_type,
            anomaly=round(severity, 4),
            class_probs=class_probs,
            next_stage_probs=next_probs,
            top_features=reasons[:3],
        )
