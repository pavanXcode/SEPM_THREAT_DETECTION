"""Evaluation metrics for detection, stage prediction, and closed-loop response."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score


def false_alarms_per_host_day(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_hosts: int,
    duration_s: int,
) -> float:
    """Compute false alarms per host-day: FP / (n_hosts * duration_s / 86400)."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    fp = int(np.sum((yt == 0) & (yp == 1)))
    host_days = max(1e-9, float(n_hosts) * (float(duration_s) / 86400.0))
    return float(fp / host_days)


def compute_detection_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    n_hosts: int | None = None,
    duration_s: int | None = None,
) -> dict[str, float]:
    """Compute precision, recall, F1, PR-AUC, FPR, and optional false alarms/host-day."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    prec = float(precision_score(yt, yp, zero_division=0))
    rec = float(recall_score(yt, yp, zero_division=0))
    f1 = float(f1_score(yt, yp, zero_division=0))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fpr = float(fp / max(1, fp + tn))
    pr_auc = (
        float(average_precision_score(yt, y_score))
        if (y_score is not None and np.sum(yt) > 0)
        else prec * rec
    )
    out = {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "pr_auc": pr_auc,
        "fpr": fpr,
    }
    if n_hosts is not None and duration_s is not None:
        out["false_alarms_per_host_day"] = false_alarms_per_host_day(
            yt, yp, n_hosts=n_hosts, duration_s=duration_s
        )
    return out


def compute_stage_accuracy(
    y_true: list[str],
    pred_probs_list: list[dict[str, float]],
) -> dict[str, float]:
    """Compute top-1 and top-2 next-stage prediction accuracy."""
    if not y_true:
        return {"top1_acc": 0.0, "top2_acc": 0.0}
    top1 = 0
    top2 = 0
    for target, probs in zip(y_true, pred_probs_list, strict=True):
        ranked = [k for k, _ in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)]
        if ranked and ranked[0] == target:
            top1 += 1
        if target in ranked[:2]:
            top2 += 1
    n = len(y_true)
    return {"top1_acc": top1 / n, "top2_acc": top2 / n}


def mean_ci95(values: list[float]) -> dict[str, float]:
    """Return mean and 95% confidence interval half-width across runs."""
    if not values:
        return {"mean": 0.0, "ci95": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if len(arr) < 2:
        return {"mean": mean, "ci95": 0.0}
    se = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    return {"mean": mean, "ci95": 1.96 * se}


def summarize_per_campaign_recall(
    campaign_types: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute recall broken down by campaign_type."""
    out: dict[str, float] = {}
    for ctype in sorted(set(campaign_types)):
        if ctype == "benign":
            continue
        mask = (campaign_types == ctype) & (y_true == 1)
        if np.sum(mask) > 0:
            out[str(ctype)] = float(np.mean(y_pred[mask] == 1))
    return out
