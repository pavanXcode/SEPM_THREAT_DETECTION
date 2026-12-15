"""Live MLDetector and EnsembleDetector loading promoted models."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.core.bus import EventBus
from src.core.config import ThresholdsConfig, load_validated_config
from src.core.events import Alert, Window
from src.detect.anomaly import AutoencoderAnomalyDetector
from src.detect.classifier import XGBAttackClassifier
from src.detect.explain import ShapExplainer
from src.detect.fusion import compute_fused_risk
from src.detect.predictor import LSTMStagePredictor
from src.detect.rules import BaseDetector, RulesDetector
from src.features.dataset import assert_no_label_leakage
from src.simulator.topology import NetworkTopology


def infer_stage_token(features: dict[str, float]) -> str:
    """Infer coarse behavioral stage token from window features (no labels)."""
    if features.get("distinct_ports", 0.0) >= 12.0:
        return "recon"
    if features.get("failed_logins", 0.0) >= 8.0:
        return "brute_force"
    if features.get("new_admin_login", 0.0) >= 1.0:
        return "lateral_movement"
    if features.get("bytes_out_sum", 0.0) >= 400_000.0:
        return "exfiltration"
    if features.get("periodicity_score", 0.0) >= 0.55:
        return "beacon"
    if features.get("bytes_in_sum", 0.0) >= 1_200_000.0:
        return "mass_file_access"
    return "recon"


_infer_stage_token = infer_stage_token


class MLDetector(BaseDetector):
    """Scores streaming windows using promoted AE + XGBoost + LSTM + Fusion + SHAP."""

    def __init__(
        self,
        config: ThresholdsConfig,
        topology: NetworkTopology,
        registry_dir: Path = Path("models/promoted"),
        bus: EventBus | None = None,
    ) -> None:
        self.config = config
        self.topology = topology
        self.registry_dir = registry_dir
        self.bus = bus
        self._alert_seq = 0
        self._host_stages: dict[str, list[str]] = defaultdict(list)

        self.feature_cols: list[str] = json.loads(
            (registry_dir / "feature_cols.json").read_text(encoding="utf-8")
        )
        assert_no_label_leakage(self.feature_cols)

        ae_ckpt = torch.load(registry_dir / "ae.pt", map_location="cpu", weights_only=False)
        self.ae = AutoencoderAnomalyDetector(input_dim=int(ae_ckpt["input_dim"]))
        self.ae.net.load_state_dict(ae_ckpt["state_dict"])
        self.ae.threshold = float(ae_ckpt["threshold"])
        self.ae.scale_ref = float(ae_ckpt["scale_ref"])
        self.ae.scaler = ae_ckpt["scaler"]

        with (registry_dir / "xgb.pkl").open("rb") as fh:
            self.clf: XGBAttackClassifier = pickle.load(fh)

        lstm_ckpt = torch.load(registry_dir / "lstm.pt", map_location="cpu", weights_only=False)
        self.lstm = LSTMStagePredictor(seq_len=int(lstm_ckpt["seq_len"]))
        self.lstm.net.load_state_dict(lstm_ckpt["state_dict"])

        self.explainer = ShapExplainer(self.clf.model, self.feature_cols)

    @classmethod
    def from_yaml(
        cls,
        thresholds_path: Path,
        topology: NetworkTopology,
        registry_dir: Path = Path("models/promoted"),
        bus: EventBus | None = None,
    ) -> MLDetector:
        cfg = load_validated_config(thresholds_path, ThresholdsConfig)
        return cls(config=cfg, topology=topology, registry_dir=registry_dir, bus=bus)

    def handle_window(self, window: Window) -> Alert | None:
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
        assert_no_label_leakage(window.features.keys())
        vec = np.array(
            [[float(window.features.get(c, 0.0)) for c in self.feature_cols]],
            dtype=np.float64,
        )
        anomaly = float(self.ae.score(vec)[0])
        probs = self.clf.predict_proba_dict(vec)[0]
        benign_p = float(probs.get("benign", 1.0))
        attack_prob = float(max(0.0, 1.0 - benign_p))

        # Predicted campaign class
        non_benign = {k: v for k, v in probs.items() if k != "benign"}
        best_cls = max(non_benign, key=non_benign.get) if non_benign else "benign"

        # Stage prediction via LSTM
        stage_tok = _infer_stage_token(window.features)
        seq = self._host_stages[window.host]
        if not seq or seq[-1] != stage_tok:
            seq.append(stage_tok)
            if len(seq) > 6:
                del seq[0]
        next_stage_probs = self.lstm.predict_proba(seq)
        max_next_attack = max(
            (v for k, v in next_stage_probs.items() if k != "none"),
            default=0.0,
        )

        crit = self.topology.get_criticality(window.host)
        fw = self.config.fusion
        risk = compute_fused_risk(
            anomaly_score=anomaly,
            attack_prob=attack_prob,
            next_stage_prob=max_next_attack,
            criticality=crit,
            w1=fw.get("w1", 0.35),
            w2=fw.get("w2", 0.40),
            w3=fw.get("w3", 0.25),
        )

        if risk < self.config.alert_risk_threshold or attack_prob < 0.35:
            return None

        cls_idx = self.clf.label_to_idx.get(best_cls, 0)
        top_reasons = self.explainer.explain_row(vec[0], class_idx=cls_idx, width_s=window.width_s)
        self._alert_seq += 1

        return Alert(
            id=f"ml-{self._alert_seq:05d}",
            ts=window.t_start + window.width_s,
            host=window.host,
            risk=round(risk, 4),
            attack_type=best_cls,
            anomaly=round(anomaly, 4),
            class_probs={k: round(v, 3) for k, v in probs.items()},
            next_stage_probs=next_stage_probs,
            top_features=top_reasons,
        )


class EnsembleDetector(BaseDetector):
    """Combines RulesDetector and MLDetector, taking the higher-risk alert."""

    def __init__(
        self,
        rules: RulesDetector,
        ml: MLDetector,
        bus: EventBus | None = None,
    ) -> None:
        self.rules = rules
        self.ml = ml
        self.bus = bus

    def handle_window(self, window: Window) -> Alert | None:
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
        r_al = self.rules.score(window)
        m_al = self.ml.score(window)
        if r_al is None:
            return m_al
        if m_al is None:
            return r_al
        return m_al if m_al.risk >= r_al.risk else r_al


def build_detector(
    detector_name: str,
    config_dir: Path,
    topology: NetworkTopology,
    bus: EventBus | None = None,
    registry_dir: Path = Path("models/promoted"),
) -> BaseDetector:
    """Factory selecting ``rules``, ``ml``, or ``ensemble`` detector."""
    thresh_path = config_dir / "thresholds.yaml"
    if detector_name == "rules":
        return RulesDetector.from_yaml(thresh_path, topology, bus)
    if detector_name == "ml":
        if not (registry_dir / "promoted.json").exists():
            return RulesDetector.from_yaml(thresh_path, topology, bus)
        return MLDetector.from_yaml(thresh_path, topology, registry_dir=registry_dir, bus=bus)
    if detector_name == "ensemble":
        rules = RulesDetector.from_yaml(thresh_path, topology, bus)
        if not (registry_dir / "promoted.json").exists():
            return rules
        ml = MLDetector.from_yaml(thresh_path, topology, registry_dir=registry_dir, bus=bus)
        return EnsembleDetector(rules=rules, ml=ml, bus=bus)
    raise ValueError(f"Unknown detector '{detector_name}'")
