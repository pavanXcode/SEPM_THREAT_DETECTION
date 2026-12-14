"""Population Stability Index (PSI) drift monitor per feature."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index between reference and current arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    if len(exp) == 0 or len(act) == 0:
        return 0.0
    lo = float(min(np.min(exp), np.min(act)))
    hi = float(max(np.max(exp), np.max(act)))
    if hi - lo < 1e-9:
        return 0.0

    edges = np.linspace(lo, hi, bins + 1)
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(act)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def check_feature_drift(
    ref_df: pd.DataFrame,
    cur_df: pd.DataFrame,
    feature_cols: list[str],
    psi_threshold: float = 0.2,
) -> dict[str, Any]:
    """Compute PSI per feature and flag any feature exceeding ``psi_threshold``."""
    psi_by_feature: dict[str, float] = {}
    drifted: list[str] = []
    for col in feature_cols:
        psi = compute_psi(ref_df[col].to_numpy(), cur_df[col].to_numpy())
        psi_by_feature[col] = round(psi, 4)
        if psi > psi_threshold:
            drifted.append(col)
    return {
        "drift_detected": len(drifted) > 0,
        "drifted_features": drifted,
        "psi_by_feature": psi_by_feature,
        "threshold": psi_threshold,
    }
