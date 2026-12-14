"""SHAP explainability rendered as plain-language alert reasons."""

from __future__ import annotations

import numpy as np
import shap

FEATURE_LABELS: dict[str, str] = {
    "distinct_ports": "distinct ports",
    "distinct_dsts": "distinct destinations",
    "new_dsts": "new destinations",
    "flow_count": "flows",
    "bytes_out_sum": "outbound bytes",
    "bytes_in_sum": "inbound bytes",
    "out_in_ratio": "out/in byte ratio",
    "bytes_out_max": "max outbound flow",
    "upload_rate_trend": "upload acceleration",
    "iat_mean": "inter-arrival mean",
    "iat_var": "inter-arrival variance",
    "periodicity_score": "beacon periodicity",
    "failed_logins": "failed logins",
    "success_logins": "successful logins",
    "auth_fail_ratio": "auth failure ratio",
    "success_after_failures": "login after failures",
    "new_admin_login": "new admin/server login",
    "hour_of_day": "hour of day",
    "role_code": "host role",
    "baseline_deviation": "baseline deviation",
    "out_degree": "graph out-degree",
    "new_edges": "new graph edges",
    "cross_zone_edges": "cross-zone edges",
}


class ShapExplainer:
    """Computes top-3 SHAP feature contributions as plain-language strings."""

    def __init__(self, xgb_model: object, feature_cols: list[str]) -> None:
        self.feature_cols = feature_cols
        self.explainer = shap.TreeExplainer(xgb_model)

    def explain_row(self, x_row: np.ndarray, class_idx: int, width_s: int = 60) -> list[str]:
        """Return top 3 plain-language feature explanations for a single window row."""
        arr = np.asarray(x_row, dtype=np.float64).reshape(1, -1)
        sv = self.explainer.shap_values(arr)
        if isinstance(sv, list):
            contrib = np.asarray(sv[class_idx][0], dtype=np.float64)
        elif sv.ndim == 3:
            contrib = np.asarray(sv[0, :, class_idx], dtype=np.float64)
        else:
            contrib = np.asarray(sv[0], dtype=np.float64)

        top_indices = np.argsort(np.abs(contrib))[::-1][:3]
        horizon = "1 minute" if width_s == 60 else "5 minutes"
        reasons: list[str] = []
        for idx in top_indices:
            col = self.feature_cols[int(idx)]
            val = float(arr[0, int(idx)])
            label = FEATURE_LABELS.get(col, col)
            if col in ("bytes_out_sum", "bytes_in_sum", "bytes_out_max") and val >= 1000:
                val_str = f"{val / 1000.0:.1f} KB"
            elif col in ("periodicity_score", "out_in_ratio", "baseline_deviation"):
                val_str = f"{val:.2f}"
            else:
                val_str = f"{int(round(val))}"
            reasons.append(f"{val_str} {label} in {horizon}")
        return reasons
