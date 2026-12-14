"""Risk score fusion across anomaly, classifier, and next-stage probability."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def compute_fused_risk(
    anomaly_score: float,
    attack_prob: float,
    next_stage_prob: float,
    criticality: float,
    w1: float,
    w2: float,
    w3: float,
) -> float:
    """Compute fused risk from anomaly, attack probability, next-stage prob, and criticality."""
    raw = w1 * anomaly_score + w2 * attack_prob + w3 * next_stage_prob
    crit_factor = 0.75 + 0.25 * criticality
    return float(np.clip(raw * crit_factor, 0.0, 1.0))


def fit_fusion_weights(
    anomaly_scores: np.ndarray,
    attack_probs: np.ndarray,
    next_stage_probs: np.ndarray,
    criticalities: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Grid-search normalized fusion weights (w1, w2, w3) on validation data."""
    best_ap = -1.0
    best_weights = {"w1": 0.35, "w2": 0.40, "w3": 0.25}
    crit_factor = 0.75 + 0.25 * criticalities

    for w1 in (0.2, 0.3, 0.4, 0.5):
        for w2 in (0.2, 0.3, 0.4, 0.5):
            w3 = round(1.0 - w1 - w2, 2)
            if w3 < 0.05:
                continue
            scores = np.clip(
                (w1 * anomaly_scores + w2 * attack_probs + w3 * next_stage_probs) * crit_factor,
                0.0,
                1.0,
            )
            ap = float(average_precision_score(y_true, scores)) if np.sum(y_true) > 0 else 0.0
            if ap > best_ap:
                best_ap = ap
                best_weights = {"w1": float(w1), "w2": float(w2), "w3": float(w3)}
    return best_weights
