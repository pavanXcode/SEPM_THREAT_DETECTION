"""Step 11 ML training and acceptance gate tests."""

from __future__ import annotations

from pathlib import Path

from src.detect.train import run_training_pipeline
from src.features.dataset import assert_no_label_leakage


def test_step11_ml_training_and_gates(tmp_path: Path) -> None:
    # Run the full 30-seed split (20 train, 5 val, 5 test)
    summary = run_training_pipeline(
        config_dir=Path("configs"),
        data_root=tmp_path / "datasets",
        registry_dir=tmp_path / "promoted",
        train_seeds=list(range(1, 21)),
        val_seeds=list(range(21, 26)),
        test_seeds=list(range(26, 31)),
        campaign_types=["credential_theft", "ransomware"],
        duration_s=900,
    )

    assert_no_label_leakage(summary["feature_cols"])
    metrics = summary["metrics"]

    # Gate 1: Window IF beats per-flow IF on test seeds (PR-AUC or F1)
    assert metrics["window_if"]["pr_auc"] > metrics["flow_if"]["pr_auc"]

    # Gate 2: LSTM beats or matches Markov on next-stage accuracy
    assert metrics["lstm"]["top1_acc"] >= metrics["markov"]["top1_acc"]

    # Gate 3: XGBoost recall for brute_force and exfiltration beats window IF baseline
    sr = metrics["stage_recalls"]
    assert sr["xgb_recall_brute_force"] >= sr["win_if_recall_brute_force"]
    assert sr["xgb_recall_exfiltration"] >= sr["win_if_recall_exfiltration"]

    # Gate 4: Promoted registry artifacts & SHAP explanations exist
    assert (tmp_path / "promoted" / "promoted.json").exists()
    assert len(summary["sample_shap"]) == 3
